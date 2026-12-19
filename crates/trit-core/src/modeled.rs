use std::{
    fs::File,
    io::{self, Read, Seek, SeekFrom, Write},
};

use trit_lz::{HashMatchModel, MatchModel};
use trit_rans::{BitDecoder, BitEncoder, RansDecoder, RansEncoder};
use trit_ssm::{
    BASELINE_MODEL_ID, BatchedSsmWeights, BatchedTernarySsm, BitCtx, BitModel, BytePredictor,
    ByteToBit, Counter, DEFAULT_LEARNING_RATE, Dist256, MIXER_CONTEXTS, Mixer, ModelId, Order0,
    Order1, Order2, fixed::PROB_ONE, mixer_context,
};

pub(crate) struct Pipeline<P> {
    order0: Order0,
    order2: Order2,
    byte: ByteToBit<P>,
    matches: HashMatchModel,
    mixer: Mixer<4>,
}

impl<P: BytePredictor> Pipeline<P> {
    pub(crate) fn new(predictor: P) -> Self {
        Self::with_order2(predictor, Order2::default())
    }

    fn with_order2(predictor: P, order2: Order2) -> Self {
        Self {
            order0: Order0::new(),
            order2,
            byte: ByteToBit::new(predictor),
            matches: HashMatchModel::new(),
            mixer: Mixer::new(MIXER_CONTEXTS, DEFAULT_LEARNING_RATE),
        }
    }

    fn reset(&mut self) {
        self.order0.reset();
        self.order2.reset();
        self.byte.reset();
        self.matches.reset();
        self.mixer.reset();
    }

    fn step<E>(
        &mut self,
        ctx: &BitCtx,
        code: impl FnOnce(u16, u16, usize) -> Result<bool, E>,
    ) -> Result<bool, E> {
        let context = mixer_context(ctx.bits_seen, self.matches.match_len());
        self.mixer.set_context(context);
        let byte = self.byte.p1(ctx);
        let p1 = self.mixer.mix_probs([
            self.order0.p1(ctx),
            self.order2.p1(ctx),
            byte,
            self.matches.p1(ctx),
        ]);
        let bit = code(p1, byte, context)?;
        self.mixer.update(bit);
        self.order0.update(bit);
        self.order2.update(bit);
        self.byte.update(bit);
        self.matches.update(bit);
        Ok(bit)
    }

    pub(crate) fn encode(&mut self, raw: &[u8], probabilities: &mut Vec<u16>) -> Vec<u8> {
        self.reset();
        probabilities.clear();
        probabilities.reserve(raw.len() * 8);
        self.encode_forward(raw, 0, |p1| {
            probabilities.push(p1);
            Ok::<_, std::convert::Infallible>(())
        })
        .unwrap();
        encode_probabilities(raw, probabilities)
    }

    fn encode_forward<E>(
        &mut self,
        raw: &[u8],
        start: usize,
        mut record: impl FnMut(u16) -> Result<(), E>,
    ) -> Result<(), E> {
        for (byte_index, &byte) in raw.iter().enumerate().skip(start) {
            for bits_seen in 0..8 {
                let ctx = BitCtx {
                    byte_index,
                    bits_seen,
                    prefix: if bits_seen == 0 {
                        0
                    } else {
                        byte >> (8 - bits_seen)
                    },
                };
                self.step(&ctx, |p1, _, _| {
                    record(p1)?;
                    Ok(byte & (0x80 >> bits_seen) != 0)
                })?;
            }
        }
        Ok(())
    }

    pub(crate) fn decode(&mut self, payload: &[u8], raw: &mut [u8]) -> io::Result<()> {
        self.reset();
        let error = |_| super::invalid("invalid modeled rANS payload");
        let mut decoder = RansDecoder::new(payload).map_err(error)?;
        for (byte_index, byte) in raw.iter_mut().enumerate() {
            *byte = 0;
            for bits_seen in 0..8 {
                let ctx = BitCtx {
                    byte_index,
                    bits_seen,
                    prefix: *byte,
                };
                let bit = self
                    .step(&ctx, |p1, _, _| BitDecoder::decode_bit(&mut decoder, p1))
                    .map_err(error)?;
                *byte = (*byte << 1) | u8::from(bit);
            }
        }
        decoder.finish().map_err(error)
    }
}

const SSM_MATCH_SKIP: usize = 5;
const SSM_STRIDE: usize = 4;
const APM_CONTEXTS: usize = 16 * 16 * MIXER_CONTEXTS;
const APM_SIZE: usize = 16 * APM_CONTEXTS;
const NEUTRAL_BUCKET: usize = ((PROB_ONE / 2) >> 8) as usize;

pub(crate) struct FastPipeline<P> {
    baseline: Pipeline<Order1>,
    neural: ByteToBit<P>,
    apm: Vec<Counter>,
    phase: usize,
}

impl<P: BytePredictor> FastPipeline<P> {
    pub(crate) fn new(predictor: P) -> Self {
        Self::with_baseline(predictor, Pipeline::new(Order1::new()))
    }

    fn with_baseline(predictor: P, baseline: Pipeline<Order1>) -> Self {
        Self {
            baseline,
            neural: ByteToBit::new(predictor),
            apm: vec![Counter::new(); APM_SIZE],
            phase: 0,
        }
    }

    fn reset(&mut self) {
        self.baseline.reset();
        self.neural.reset();
        self.apm.fill(Counter::new());
        self.phase = 0;
    }

    fn start_byte(&mut self) -> bool {
        let len = self.baseline.matches.match_len();
        let neural = len < SSM_MATCH_SKIP && self.phase == 0;
        if len < SSM_MATCH_SKIP {
            self.phase = (self.phase + 1) % SSM_STRIDE;
        }
        neural
    }

    fn step<E>(
        &mut self,
        ctx: &BitCtx,
        neural: bool,
        code: impl FnOnce(u16, u16) -> Result<bool, E>,
    ) -> Result<bool, E> {
        let bit = self.baseline.step(ctx, |base, order1, context| {
            let offset = ((usize::from(base >> 8) << 4) | usize::from(order1 >> 8))
                * MIXER_CONTEXTS
                + context;
            let anchor = NEUTRAL_BUCKET * APM_CONTEXTS + offset;
            let mut prob = self.apm[anchor].p1();
            let neural_index = neural
                .then(|| usize::from(self.neural.p1(ctx) >> 8))
                .filter(|&bucket| bucket != NEUTRAL_BUCKET)
                .map(|bucket| bucket * APM_CONTEXTS + offset);
            if let Some(index) = neural_index {
                prob = (7 * prob + self.apm[index].p1() + 4) / 8;
            }
            let p1 = (base + prob).div_ceil(2);
            let bit = code(p1, base)?;
            self.apm[anchor].update(bit, 30);
            if let Some(index) = neural_index {
                self.apm[index].update(bit, 30);
            }
            Ok(bit)
        })?;
        if neural {
            self.neural.update(bit);
        }
        Ok(bit)
    }

    #[cfg(test)]
    fn encode_with_baseline(
        &mut self,
        raw: &[u8],
        probabilities: &mut Vec<u16>,
        baseline_probabilities: &mut Vec<u16>,
    ) -> (Vec<u8>, Vec<u8>) {
        self.reset();
        probabilities.clear();
        probabilities.reserve(raw.len() * 8);
        baseline_probabilities.clear();
        baseline_probabilities.reserve(raw.len() * 8);
        for (byte_index, &byte) in raw.iter().enumerate() {
            let neural = self.start_byte();
            let mut prefix = 0;
            for bits_seen in 0..8 {
                let ctx = BitCtx {
                    byte_index,
                    bits_seen,
                    prefix,
                };
                let bit = byte & (0x80 >> bits_seen) != 0;
                self.step(&ctx, neural, |fast, base| {
                    probabilities.push(fast);
                    baseline_probabilities.push(base);
                    Ok::<_, std::convert::Infallible>(bit)
                })
                .unwrap();
                prefix = (prefix << 1) | u8::from(bit);
            }
        }
        (
            encode_probabilities(raw, baseline_probabilities),
            encode_probabilities(raw, probabilities),
        )
    }

    pub(crate) fn decode(&mut self, payload: &[u8], raw: &mut [u8]) -> io::Result<()> {
        self.reset();
        let error = |_| super::invalid("invalid modeled rANS payload");
        let mut decoder = RansDecoder::new(payload).map_err(error)?;
        for (byte_index, byte) in raw.iter_mut().enumerate() {
            let neural = self.start_byte();
            *byte = 0;
            for bits_seen in 0..8 {
                let ctx = BitCtx {
                    byte_index,
                    bits_seen,
                    prefix: *byte,
                };
                let bit = self
                    .step(&ctx, neural, |p1, _| decoder.decode_bit(p1))
                    .map_err(error)?;
                *byte = (*byte << 1) | u8::from(bit);
            }
        }
        decoder.finish().map_err(error)
    }
}

fn encode_probabilities(raw: &[u8], probabilities: &[u16]) -> Vec<u8> {
    let mut encoder = RansEncoder::with_capacity(raw.len());
    for (index, &p1) in probabilities.iter().enumerate().rev() {
        BitEncoder::encode_bit(
            &mut encoder,
            p1,
            raw[index / 8] & (0x80 >> (index % 8)) != 0,
        )
        .unwrap();
    }
    encoder.finish()
}

const PROBABILITY_BLOCK: usize = 64 * 1024;

// Models predict forward, but a single rANS state consumes probabilities
// backward. Each stream has its own region and one block of resident scratch.
struct ProbabilitySpool {
    file: File,
    streams: [ProbabilityStream; 5],
}

struct ProbabilityStream {
    offset: u64,
    written: usize,
    pending: Vec<u8>,
}

impl ProbabilityStream {
    fn flush(&mut self, file: &mut File) -> io::Result<()> {
        if !self.pending.is_empty() {
            file.seek(SeekFrom::Start(self.offset + self.written as u64))?;
            file.write_all(&self.pending)?;
            self.written += self.pending.len();
            self.pending.clear();
        }
        Ok(())
    }
}

impl ProbabilitySpool {
    fn new(lengths: [usize; 5]) -> io::Result<Self> {
        let mut offset = 0;
        Ok(Self {
            file: tempfile::tempfile()?,
            streams: lengths.map(|len| {
                let start = offset;
                offset += (len * 16) as u64;
                ProbabilityStream {
                    offset: start,
                    written: 0,
                    pending: Vec::with_capacity(PROBABILITY_BLOCK.min(len * 16)),
                }
            }),
        })
    }

    fn push(&mut self, i: usize, p1: u16) -> io::Result<()> {
        let stream = &mut self.streams[i];
        stream.pending.extend_from_slice(&p1.to_le_bytes());
        if stream.pending.len() == PROBABILITY_BLOCK {
            stream.flush(&mut self.file)?;
        }
        Ok(())
    }

    fn encode(&mut self, i: usize, raw: &[u8]) -> io::Result<Vec<u8>> {
        let stream = &mut self.streams[i];
        let mut encoder = RansEncoder::with_capacity(raw.len());
        let mut bit = raw.len() * 8;
        let mut encode_block = |bytes: &[u8]| {
            for p in bytes.as_chunks::<2>().0.iter().rev() {
                bit -= 1;
                encoder.encode_bit(
                    u16::from_le_bytes(*p),
                    raw[bit / 8] & (0x80 >> (bit % 8)) != 0,
                );
            }
        };
        encode_block(&stream.pending);
        if stream.written != 0 {
            stream.pending.resize(PROBABILITY_BLOCK, 0);
            for offset in (0..stream.written).step_by(PROBABILITY_BLOCK).rev() {
                self.file
                    .seek(SeekFrom::Start(stream.offset + offset as u64))?;
                self.file.read_exact(&mut stream.pending)?;
                encode_block(&stream.pending);
            }
        }
        debug_assert_eq!(bit, 0);
        Ok(encoder.finish())
    }
}

#[derive(Clone, Copy)]
struct CachedDistribution(Dist256);

impl BytePredictor for CachedDistribution {
    fn reset(&mut self) {}
    fn predict(&mut self) -> &Dist256 {
        &self.0
    }
    fn update(&mut self, _: u8) {}
    fn model_id(&self) -> ModelId {
        BASELINE_MODEL_ID
    }
}

pub(crate) struct BatchPipeline<'a> {
    neural: BatchedTernarySsm<'a>,
    streams: [FastPipeline<CachedDistribution>; 4],
}

impl<'a> BatchPipeline<'a> {
    pub(crate) fn new(weights: &'a BatchedSsmWeights) -> Self {
        Self {
            neural: BatchedTernarySsm::new(weights),
            streams: std::array::from_fn(|_| {
                FastPipeline::with_baseline(
                    CachedDistribution([256; 256]),
                    Pipeline::with_order2(Order1::new(), Order2::new_lazy()),
                )
            }),
        }
    }

    pub(crate) fn encode(mut self, raw: &[u8]) -> io::Result<(Vec<u8>, Vec<u8>)> {
        let mut tail = raw;
        let inputs: [_; 4] =
            std::array::from_fn(|i| tail.split_off(..stream_len(raw.len(), i)).unwrap());
        let mut probabilities = ProbabilitySpool::new(std::array::from_fn(|i| {
            inputs.get(i).map_or(raw.len(), |input| input.len())
        }))?;
        batch_bytes(
            &mut self.neural,
            &mut self.streams,
            inputs.map(<[u8]>::len),
            |i, byte_index, stream, neural| {
                let byte = inputs[i][byte_index];
                code_byte(stream, byte_index, neural, |bits_seen, p1, base| {
                    probabilities.push(i, p1)?;
                    if i == 0 {
                        probabilities.push(4, base)?;
                    }
                    Ok::<_, io::Error>(byte & (0x80 >> bits_seen) != 0)
                })
            },
        )?;
        let mut streams = self.streams.into_iter();
        let mut baseline = streams.next().unwrap().baseline;
        drop(streams);
        let mut encoded = Vec::with_capacity(4);
        for (i, input) in inputs.into_iter().enumerate() {
            encoded.push(probabilities.encode(i, input)?);
        }
        let mut payload = Vec::with_capacity(12 + encoded.iter().map(Vec::len).sum::<usize>());
        for lane in &encoded[..3] {
            payload.extend_from_slice(&(lane.len() as u32).to_be_bytes());
        }
        for lane in encoded {
            payload.extend(lane);
        }
        baseline.encode_forward(raw, inputs[0].len(), |p1| probabilities.push(4, p1))?;
        let baseline = probabilities.encode(4, raw)?;
        Ok((baseline, payload))
    }

    pub(crate) fn decode(mut self, payload: &[u8], mut raw: &mut [u8]) -> io::Result<()> {
        let bad_frame = || super::invalid("invalid batched SSM stream lengths");
        let error = |_| super::invalid("invalid batched SSM rANS payload");
        let (lengths, mut tail) = payload.split_at_checked(12).ok_or_else(bad_frame)?;
        let mut decoders = Vec::with_capacity(4);
        let mut outputs = Vec::with_capacity(4);
        let raw_len = raw.len();
        for i in 0..4 {
            let len = if i < 3 {
                u32::from_be_bytes(lengths[i * 4..i * 4 + 4].try_into().unwrap()) as usize
            } else {
                tail.len()
            };
            let lane = tail.split_off(..len).ok_or_else(bad_frame)?;
            decoders.push(RansDecoder::new(lane).map_err(error)?);
            outputs.push(raw.split_off_mut(..stream_len(raw_len, i)).unwrap());
        }
        batch_bytes(
            &mut self.neural,
            &mut self.streams,
            std::array::from_fn(|i| outputs[i].len()),
            |i, byte_index, stream, neural| {
                let byte = code_byte(stream, byte_index, neural, |_, p1, _| {
                    decoders[i].decode_bit(p1).map_err(error)
                })?;
                outputs[i][byte_index] = byte;
                Ok::<_, io::Error>(byte)
            },
        )?;
        for decoder in decoders {
            decoder.finish().map_err(error)?;
        }
        Ok(())
    }
}

fn stream_len(raw_len: usize, lane: usize) -> usize {
    raw_len / 4 + usize::from(lane < raw_len % 4)
}

fn batch_bytes<E>(
    model: &mut BatchedTernarySsm,
    streams: &mut [FastPipeline<CachedDistribution>; 4],
    lengths: [usize; 4],
    mut code: impl FnMut(usize, usize, &mut FastPipeline<CachedDistribution>, bool) -> Result<u8, E>,
) -> Result<(), E> {
    let mut indices = [0; 4];
    while indices != lengths {
        let mut update = [None; 4];
        let mut ready = std::array::from_fn::<_, 4, _>(|lane| indices[lane] == lengths[lane]);
        // Match-only bytes do not advance the SSM clock. Each live lane
        // contributes at most one neural byte to the next model step.
        while !ready.iter().all(|&done| done) {
            for (lane, stream) in streams.iter_mut().enumerate() {
                if ready[lane] {
                    continue;
                }
                let byte_index = indices[lane];
                indices[lane] += 1;
                let neural = stream.start_byte();
                if neural {
                    stream.neural.predictor_mut().0 = model.distributions()[lane];
                }
                let byte = code(lane, byte_index, stream, neural)?;
                ready[lane] = neural || indices[lane] == lengths[lane];
                if neural && indices[lane] < lengths[lane] {
                    update[lane] = Some(byte);
                }
            }
        }
        model.update(update);
    }
    Ok(())
}

fn code_byte<E>(
    stream: &mut FastPipeline<CachedDistribution>,
    byte_index: usize,
    neural: bool,
    mut code: impl FnMut(u8, u16, u16) -> Result<bool, E>,
) -> Result<u8, E> {
    let mut prefix = 0;
    for bits_seen in 0..8 {
        let ctx = BitCtx {
            byte_index,
            bits_seen,
            prefix,
        };
        let bit = stream.step(&ctx, neural, |p1, base| code(bits_seen, p1, base))?;
        prefix = (prefix << 1) | u8::from(bit);
    }
    Ok(prefix)
}

#[cfg(test)]
mod tests {
    use super::*;
    use trit_ssm::{Dist256, ModelId};

    #[derive(Default)]
    struct RecordingPredictor {
        predicts: usize,
        updates: Vec<u8>,
    }

    impl BytePredictor for RecordingPredictor {
        fn reset(&mut self) {
            self.predicts = 0;
            self.updates.clear();
        }

        fn predict(&mut self) -> &Dist256 {
            self.predicts += 1;
            &[256; 256]
        }

        fn update(&mut self, byte: u8) {
            self.updates.push(byte);
        }

        fn model_id(&self) -> ModelId {
            trit_ssm::BASELINE_MODEL_ID
        }
    }

    #[test]
    fn a_mid_byte_match_break_does_not_reenable_the_byte_model_until_next_byte() {
        let raw = b"!abcde\x00abcde\x80z";
        let mut pipeline = FastPipeline::new(RecordingPredictor::default());
        let (_, encoded) = pipeline.encode_with_baseline(raw, &mut Vec::new(), &mut Vec::new());
        let expected = b"!dbz";
        assert_eq!(pipeline.neural.predictor().updates, expected);
        assert_eq!(pipeline.neural.predictor().predicts, expected.len());

        let mut decoded = [0; 14];
        pipeline.decode(&encoded, &mut decoded).unwrap();
        assert_eq!(&decoded, raw);
        assert_eq!(pipeline.neural.predictor().updates, expected);
        assert_eq!(pipeline.neural.predictor().predicts, expected.len());
    }

    #[test]
    fn shared_encode_matches_separate_payloads() {
        let raw = b"abcde\x00abcde\x80z and then abcde\x00abcde\x80z".repeat(3);
        let mut fast = FastPipeline::new(RecordingPredictor::default());
        let mut baseline = Pipeline::<Order1>::new(Order1::new());
        let mut p = Vec::new();
        let mut q = Vec::new();
        let expected = baseline.encode(&raw, &mut p);
        let (base, encoded) = fast.encode_with_baseline(&raw, &mut p, &mut q);
        assert_eq!(base, expected);
        let mut decoded = vec![0; raw.len()];
        fast.decode(&encoded, &mut decoded).unwrap();
        assert_eq!(decoded, raw);
    }

    #[test]
    fn batched_encode_reuses_the_first_stream_without_changing_the_baseline() {
        let weights =
            BatchedSsmWeights::new(crate::SsmWeights::parse(crate::FAST_WEIGHTS).unwrap());
        let mut baseline = Pipeline::new(Order1::new());
        let mut p = Vec::new();
        let raw = b"abcde\x00abcde\x80z and then abcde\x00abcde\x80z".repeat(3);
        for len in [raw.len(), 0, 3, raw.len() - 1] {
            let input = &raw[..len];
            let expected = baseline.encode(input, &mut p);
            let (base, encoded) = BatchPipeline::new(&weights).encode(input).unwrap();
            assert_eq!(base, expected);
            let mut decoded = vec![0; len];
            BatchPipeline::new(&weights)
                .decode(&encoded, &mut decoded)
                .unwrap();
            assert_eq!(decoded, input);
        }
    }

    #[test]
    fn probability_spool_preserves_reverse_order_across_interleaved_blocks() {
        let lengths = [0, 1, 4096, 4097, 8193];
        let inputs = lengths.map(|len| vec![0b0110_1001; len]);
        let mut spool = ProbabilitySpool::new(lengths).unwrap();
        let p1 = |stream, bit| (1 + (stream * 23 + bit * 19) % 4095) as u16;
        for bit in 0..lengths[4] * 8 {
            for (stream, len) in lengths.into_iter().enumerate() {
                if bit < len * 8 {
                    spool.push(stream, p1(stream, bit)).unwrap();
                }
            }
        }
        for (stream, raw) in inputs.iter().enumerate() {
            let probs: Vec<_> = (0..raw.len() * 8).map(|bit| p1(stream, bit)).collect();
            assert_eq!(
                spool.encode(stream, raw).unwrap(),
                encode_probabilities(raw, &probs)
            );
        }
    }
}
