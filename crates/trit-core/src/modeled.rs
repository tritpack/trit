use std::io;

use rayon::prelude::*;

use trit_lz::{DEFAULT_MIN_LEN, DEFAULT_TABLE_LOG2, HashMatchModel, MatchModel};
use trit_rans::{BitDecoder, BitEncoder, RansDecoder, RansEncoder};
use trit_ssm::{
    BASELINE_MODEL_ID, BatchedSsmWeights, BatchedTernarySsm, BitCtx, BitModel, BytePredictor,
    ByteToBit, Counter, DEFAULT_LEARNING_RATE, Dist256, MIXER_CONTEXTS, Mixer, ModelId, Order0,
    Order1, Order2, TernarySsm, fixed::PROB_ONE, mixer_context,
};

pub(crate) struct Pipeline<P> {
    order0: Order0,
    order2: Order2,
    byte: ByteToBit<P>,
    blend: Blend,
}

struct Blend {
    matches: HashMatchModel,
    mixer: Mixer<4>,
}

impl Blend {
    fn new(matches: HashMatchModel) -> Self {
        Self {
            matches,
            mixer: Mixer::new(MIXER_CONTEXTS, DEFAULT_LEARNING_RATE),
        }
    }

    #[inline]
    fn predict(&mut self, ctx: &BitCtx, [order0, order2, order1]: [u16; 3]) -> (u16, usize) {
        let context = mixer_context(ctx.bits_seen, self.matches.match_len());
        self.mixer.set_context(context);
        let p1 = self
            .mixer
            .mix_probs([order0, order2, order1, self.matches.p1(ctx)]);
        (p1, context)
    }

    #[inline]
    fn update(&mut self, bit: bool) {
        self.mixer.update(bit);
        self.matches.update(bit);
    }
}

impl<P: BytePredictor> Pipeline<P> {
    pub(crate) fn new(predictor: P) -> Self {
        Self::with_models(predictor, Order2::default(), HashMatchModel::new())
    }

    fn with_models(predictor: P, order2: Order2, matches: HashMatchModel) -> Self {
        Self {
            order0: Order0::new(),
            order2,
            byte: ByteToBit::new(predictor),
            blend: Blend::new(matches),
        }
    }

    fn reset(&mut self) {
        self.order0.reset();
        self.order2.reset();
        self.byte.reset();
        self.blend.matches.reset();
        self.blend.mixer.reset();
    }

    #[inline(always)]
    fn step<E>(
        &mut self,
        ctx: &BitCtx,
        code: impl FnOnce(u16, u16, usize) -> Result<bool, E>,
    ) -> Result<bool, E> {
        let probs = self.predictors(ctx);
        let (p1, context) = self.blend.predict(ctx, probs);
        let bit = code(p1, probs[2], context)?;
        self.update(bit);
        Ok(bit)
    }

    #[inline]
    fn predictors(&mut self, ctx: &BitCtx) -> [u16; 3] {
        [self.order0.p1(ctx), self.order2.p1(ctx), self.byte.p1(ctx)]
    }

    #[inline]
    fn update(&mut self, bit: bool) {
        self.order0.update(bit);
        self.order2.update(bit);
        self.byte.update(bit);
        self.blend.update(bit);
    }

    pub(crate) fn encode(&mut self, raw: &[u8], probabilities: &mut Vec<u16>) -> Vec<u8> {
        self.reset();
        probabilities.clear();
        probabilities.reserve(raw.len() * 8);
        for (byte_index, &byte) in raw.iter().enumerate() {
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
                    probabilities.push(p1);
                    Ok::<_, std::convert::Infallible>(byte & (0x80 >> bits_seen) != 0)
                })
                .unwrap();
            }
        }
        encode_probabilities(raw, probabilities)
    }

    fn encode_packed(&mut self, raw: &[u8], limit: usize) -> Option<Vec<u8>> {
        let mut probabilities = Vec::with_capacity(raw.len());
        self.append_probabilities(raw, 0, &mut probabilities);
        encode_packed(raw, &probabilities, limit)
    }

    fn append_probabilities(
        &mut self,
        raw: &[u8],
        offset: usize,
        probabilities: &mut Vec<PackedByte>,
    ) {
        for (i, &byte) in raw.iter().enumerate() {
            probabilities.push(PackedByte::new(|bits_seen| {
                let ctx = BitCtx {
                    byte_index: offset + i,
                    bits_seen,
                    prefix: (u16::from(byte) >> (8 - bits_seen)) as u8,
                };
                let mut probability = 0;
                self.step(&ctx, |p1, _, _| {
                    probability = p1;
                    Ok::<_, std::convert::Infallible>(byte & (0x80 >> bits_seen) != 0)
                })
                .unwrap();
                probability
            }));
        }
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
    neural: ByteToBit<P>,
    apm: Vec<Counter>,
    phase: usize,
}

impl<P: BytePredictor> FastPipeline<P> {
    pub(crate) fn new(predictor: P) -> Self {
        Self {
            neural: ByteToBit::new(predictor),
            apm: vec![Counter::new(); APM_SIZE],
            phase: 0,
        }
    }

    fn reset(&mut self, baseline: &mut Pipeline<Order1>) {
        baseline.reset();
        self.neural.reset();
        self.apm.fill(Counter::new());
        self.phase = 0;
    }

    fn start_byte(&mut self, baseline: &Pipeline<Order1>) -> bool {
        let len = baseline.blend.matches.match_len();
        let neural = len < SSM_MATCH_SKIP && self.phase == 0;
        if len < SSM_MATCH_SKIP {
            self.phase = (self.phase + 1) % SSM_STRIDE;
        }
        neural
    }

    #[inline(always)]
    fn step<E>(
        &mut self,
        baseline: &mut Pipeline<Order1>,
        ctx: &BitCtx,
        neural: bool,
        code: impl FnOnce(u16, u16) -> Result<bool, E>,
    ) -> Result<bool, E> {
        baseline.step(ctx, |base, order1, context| {
            self.code_bit(ctx, neural, base, order1, context, code)
        })
    }

    #[inline]
    fn code_bit<E>(
        &mut self,
        ctx: &BitCtx,
        neural: bool,
        base: u16,
        order1: u16,
        context: usize,
        code: impl FnOnce(u16, u16) -> Result<bool, E>,
    ) -> Result<bool, E> {
        let offset =
            ((usize::from(base >> 8) << 4) | usize::from(order1 >> 8)) * MIXER_CONTEXTS + context;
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
        if neural {
            self.neural.update(bit);
        }
        Ok(bit)
    }

    #[cfg(test)]
    fn encode_with_baseline(
        &mut self,
        baseline: &mut Pipeline<Order1>,
        raw: &[u8],
        probabilities: &mut Vec<u16>,
        baseline_probabilities: &mut Vec<u16>,
    ) -> (Vec<u8>, Vec<u8>) {
        self.reset(baseline);
        probabilities.clear();
        probabilities.reserve(raw.len() * 8);
        baseline_probabilities.clear();
        baseline_probabilities.reserve(raw.len() * 8);
        for (byte_index, &byte) in raw.iter().enumerate() {
            let neural = self.start_byte(baseline);
            let mut prefix = 0;
            for bits_seen in 0..8 {
                let ctx = BitCtx {
                    byte_index,
                    bits_seen,
                    prefix,
                };
                let bit = byte & (0x80 >> bits_seen) != 0;
                self.step(baseline, &ctx, neural, |fast, base| {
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

    pub(crate) fn decode(
        &mut self,
        baseline: &mut Pipeline<Order1>,
        payload: &[u8],
        raw: &mut [u8],
    ) -> io::Result<()> {
        let error = |_| super::invalid("invalid modeled rANS payload");
        let decoder = RansDecoder::new(payload).map_err(error)?;
        self.decode_stream(baseline, decoder, raw).map_err(error)
    }

    fn decode_stream(
        &mut self,
        baseline: &mut Pipeline<Order1>,
        mut decoder: RansDecoder<'_>,
        raw: &mut [u8],
    ) -> Result<(), trit_rans::Error> {
        self.reset(baseline);
        for (byte_index, byte) in raw.iter_mut().enumerate() {
            let neural = self.start_byte(baseline);
            *byte = 0;
            for bits_seen in 0..8 {
                let ctx = BitCtx {
                    byte_index,
                    bits_seen,
                    prefix: *byte,
                };
                let bit = self.step(baseline, &ctx, neural, |p1, _| decoder.decode_bit(p1))?;
                *byte = (*byte << 1) | u8::from(bit);
            }
        }
        decoder.finish()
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

// eight 12-bit probabilities in four pairs.
struct PackedByte([[u8; 3]; 4]);

impl PackedByte {
    fn new(mut probability: impl FnMut(u8) -> u16) -> Self {
        Self(std::array::from_fn(|i| {
            let a = probability(2 * i as u8);
            let b = probability(2 * i as u8 + 1);
            [a as u8, ((a >> 8) | (b << 4)) as u8, (b >> 4) as u8]
        }))
    }
}

fn encode_packed(raw: &[u8], probabilities: &[PackedByte], limit: usize) -> Option<Vec<u8>> {
    if limit < 4 {
        return None;
    }
    let mut encoder = RansEncoder::with_capacity(raw.len().min(limit));
    for (&byte, PackedByte(pairs)) in raw.iter().zip(probabilities).rev() {
        let mut bits = byte;
        for &[lo, mid, hi] in pairs.iter().rev() {
            let b = u16::from(mid >> 4) | (u16::from(hi) << 4);
            let a = u16::from(lo) | (u16::from(mid & 15) << 8);
            encoder.encode_bit(b, bits & 1 != 0);
            encoder.encode_bit(a, bits & 2 != 0);
            bits >>= 2;
        }
        if encoder.encoded_len() > limit {
            return None;
        }
    }
    Some(encoder.finish())
}

pub(crate) fn compact_baseline(len: usize) -> Pipeline<Order1> {
    Pipeline::with_models(
        Order1::new_sparse(),
        best_order2(len),
        HashMatchModel::new(),
    )
}

pub(crate) fn encode_best_baseline(raw: &[u8], limit: usize) -> Option<Vec<u8>> {
    if limit < 4 {
        return None;
    }
    compact_baseline(raw.len()).encode_packed(raw, limit)
}

fn best_order2(chunk_len: usize) -> Order2 {
    // small chunks benefit from sparse blocks; large chunks amortize direct indexing.
    if chunk_len <= 1 << 20 {
        Order2::new_lazy()
    } else {
        Order2::new_zeroed()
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
    streams: [BatchStream; 4],
}

struct BatchStream {
    baseline: Pipeline<Order1>,
    fast: FastPipeline<CachedDistribution>,
}

fn batch_baseline(order2: Order2) -> Pipeline<Order1> {
    Pipeline::with_models(Order1::new_sparse(), order2, batch_match_model())
}

fn batch_match_model() -> HashMatchModel {
    HashMatchModel::with_config(DEFAULT_MIN_LEN, DEFAULT_TABLE_LOG2 - 2)
}

pub(crate) fn encode_batch_independently(
    weights: &crate::SsmWeights,
    raw: &[u8],
) -> (Option<Vec<u8>>, Vec<u8>) {
    if raw.len() >= 1 << 16 {
        return encode_batch_sharing_prefix(weights, raw);
    }
    let encoded = {
        let mut baseline = batch_baseline(best_order2(raw.len()));
        let mut fast = FastPipeline::new(TernarySsm::new(weights.clone()));
        let mut probabilities = Vec::with_capacity(stream_len(raw.len(), 0));
        let mut tail = raw;
        std::array::from_fn(|i| {
            let lane = tail.split_off(..stream_len(raw.len(), i)).unwrap();
            encode_independent_lane(
                &mut fast,
                &mut baseline,
                lane,
                &mut probabilities,
                usize::MAX,
            )
            .unwrap()
        })
    };
    finish_batch(raw, encoded)
}

fn encode_independent_lane(
    fast: &mut FastPipeline<TernarySsm>,
    baseline: &mut Pipeline<Order1>,
    lane: &[u8],
    probabilities: &mut Vec<PackedByte>,
    limit: usize,
) -> Option<Vec<u8>> {
    if limit < 4 {
        return None;
    }
    fast.reset(baseline);
    probabilities.clear();
    for (byte_index, &byte) in lane.iter().enumerate() {
        let neural = fast.start_byte(baseline);
        probabilities.push(PackedByte::new(|bits_seen| {
            let ctx = BitCtx {
                byte_index,
                bits_seen,
                prefix: (u16::from(byte) >> (8 - bits_seen)) as u8,
            };
            let mut probability = 0;
            fast.step(baseline, &ctx, neural, |p1, _| {
                probability = p1;
                Ok::<_, std::convert::Infallible>(byte & (0x80 >> bits_seen) != 0)
            })
            .unwrap();
            probability
        }));
    }
    encode_packed(lane, probabilities, limit)
}

fn encode_batch_sharing_prefix(
    weights: &crate::SsmWeights,
    raw: &[u8],
) -> (Option<Vec<u8>>, Vec<u8>) {
    let prefix_len = stream_len(raw.len(), 0);
    let (prefix, mut tail) = raw.split_at(prefix_len);
    let mut shared = batch_baseline(Order2::new_lazy());
    let mut fast = FastPipeline::new(TernarySsm::new(weights.clone()));
    let mut fallback = Blend::new(HashMatchModel::new());
    let mut fallback_probs = Vec::with_capacity(raw.len());
    let mut probabilities = Vec::with_capacity(prefix_len);
    // both candidates start at byte zero, but their match tables and mixers differ.
    for (byte_index, &byte) in prefix.iter().enumerate() {
        let neural = fast.start_byte(&shared);
        let mut fallback_byte = [0; 8];
        probabilities.push(PackedByte::new(|bits_seen| {
            let ctx = BitCtx {
                byte_index,
                bits_seen,
                prefix: (u16::from(byte) >> (8 - bits_seen)) as u8,
            };
            let bit = byte & (0x80 >> bits_seen) != 0;
            let probs = shared.predictors(&ctx);
            let (base, context) = shared.blend.predict(&ctx, probs);
            let (ordinary, _) = fallback.predict(&ctx, probs);
            fallback_byte[usize::from(bits_seen)] = ordinary;
            let mut probability = 0;
            fast.code_bit(&ctx, neural, base, probs[2], context, |p1, _| {
                probability = p1;
                Ok::<_, std::convert::Infallible>(bit)
            })
            .unwrap();
            fallback.update(bit);
            shared.update(bit);
            probability
        }));
        fallback_probs.push(PackedByte::new(|bit| fallback_byte[usize::from(bit)]));
    }
    let first = encode_packed(prefix, &probabilities, usize::MAX).unwrap();
    drop(probabilities);
    shared.blend = fallback;
    shared.append_probabilities(tail, prefix_len, &mut fallback_probs);
    shared.blend = Blend::new(batch_match_model());
    let baseline = encode_packed(raw, &fallback_probs, raw.len().saturating_sub(1));
    drop(fallback_probs);
    let mut size = 12 + first.len();
    let mut encoded = [first, Vec::new(), Vec::new(), Vec::new()];
    let mut probabilities = Vec::with_capacity(prefix_len);
    for (i, output) in encoded.iter_mut().enumerate().skip(1) {
        let lane = tail.split_off(..stream_len(raw.len(), i)).unwrap();
        // each remaining lane needs at least its four-byte state, and fallback wins ties.
        let limit = baseline.as_ref().map_or(usize::MAX, |base| {
            base.len().saturating_sub(size + 4 * (3 - i) + 1)
        });
        let Some(payload) =
            encode_independent_lane(&mut fast, &mut shared, lane, &mut probabilities, limit)
        else {
            return (baseline, Vec::new());
        };
        size += payload.len();
        *output = payload;
    }
    (None, assemble_batch(encoded))
}

fn finish_batch(raw: &[u8], encoded: [Vec<u8>; 4]) -> (Option<Vec<u8>>, Vec<u8>) {
    let payload = assemble_batch(encoded);
    let limit = payload.len().min(raw.len().saturating_sub(1));
    (encode_best_baseline(raw, limit), payload)
}

fn assemble_batch(encoded: [Vec<u8>; 4]) -> Vec<u8> {
    let mut payload = Vec::with_capacity(12 + encoded.iter().map(Vec::len).sum::<usize>());
    for lane in &encoded[..3] {
        payload.extend_from_slice(&(lane.len() as u32).to_be_bytes());
    }
    for lane in encoded {
        payload.extend(lane);
    }
    payload
}

// These functions only run inside the caller's existing Rayon pool.
// Keep byte ranges in wire order, irrespective of task completion order.
pub(crate) fn encode_parallel(
    weights: &crate::SsmWeights,
    raw: &[u8],
) -> (Option<Vec<u8>>, Vec<u8>) {
    let (baseline, batched) = rayon::join(
        || encode_best_baseline(raw, raw.len().saturating_sub(1)),
        || {
            let mut tail = raw;
            let inputs: [_; 4] =
                std::array::from_fn(|i| tail.split_off(..stream_len(raw.len(), i)).unwrap());
            let mut encoded: [Vec<u8>; 4] = Default::default();
            encoded
                .par_iter_mut()
                .zip(inputs)
                .for_each(|(output, input)| {
                    let mut baseline = batch_baseline(best_order2(input.len()));
                    let mut fast = FastPipeline::new(TernarySsm::new(weights.clone()));
                    *output = encode_independent_lane(
                        &mut fast,
                        &mut baseline,
                        input,
                        &mut Vec::with_capacity(input.len()),
                        usize::MAX,
                    )
                    .unwrap();
                });
            assemble_batch(encoded)
        },
    );
    (baseline.filter(|b| b.len() <= batched.len()), batched)
}

pub(crate) fn decode_parallel(
    weights: &crate::SsmWeights,
    payload: &[u8],
    mut raw: &mut [u8],
) -> io::Result<()> {
    let decoders = batch_decoders(payload)?;
    let len = raw.len();
    let outputs: [_; 4] = std::array::from_fn(|i| raw.split_off_mut(..stream_len(len, i)).unwrap());
    outputs
        .into_par_iter()
        .zip(decoders)
        .try_for_each(|(out, decoder)| {
            let mut baseline = batch_baseline(best_order2(out.len()));
            FastPipeline::new(TernarySsm::new(weights.clone()))
                .decode_stream(&mut baseline, decoder, out)
                .map_err(invalid_batch_rans)
        })
}

pub(crate) fn decode_batch_independently(
    weights: &crate::SsmWeights,
    payload: &[u8],
    mut raw: &mut [u8],
) -> io::Result<()> {
    let decoders = batch_decoders(payload)?;
    let mut baseline = batch_baseline(Order2::default());
    let mut fast = FastPipeline::new(TernarySsm::new(weights.clone()));
    let raw_len = raw.len();
    for (i, decoder) in decoders.into_iter().enumerate() {
        let lane = raw.split_off_mut(..stream_len(raw_len, i)).unwrap();
        fast.decode_stream(&mut baseline, decoder, lane)
            .map_err(invalid_batch_rans)?;
    }
    Ok(())
}

impl<'a> BatchPipeline<'a> {
    pub(crate) const MIN_PAYLOAD_LEN: usize = 12 + 4 * 4;

    pub(crate) fn new(weights: &'a BatchedSsmWeights, chunk_len: usize) -> Self {
        Self {
            neural: BatchedTernarySsm::new(weights),
            streams: std::array::from_fn(|_| BatchStream {
                baseline: batch_baseline(best_order2(chunk_len)),
                fast: FastPipeline::new(CachedDistribution([256; 256])),
            }),
        }
    }

    pub(crate) fn encode(mut self, raw: &[u8]) -> (Option<Vec<u8>>, Vec<u8>) {
        let mut tail = raw;
        let inputs: [_; 4] =
            std::array::from_fn(|i| tail.split_off(..stream_len(raw.len(), i)).unwrap());
        let mut probabilities = inputs.map(|input| Vec::with_capacity(input.len()));
        batch_bytes(
            &mut self.neural,
            &mut self.streams,
            inputs.map(<[u8]>::len),
            |i, byte_index, stream, neural| {
                let byte = inputs[i][byte_index];
                let mut probs = [0; 8];
                let result = code_byte(stream, byte_index, neural, |bits_seen, p1, _| {
                    probs[usize::from(bits_seen)] = p1;
                    Ok::<_, std::convert::Infallible>(byte & (0x80 >> bits_seen) != 0)
                });
                probabilities[i].push(PackedByte::new(|bit| probs[usize::from(bit)]));
                result
            },
        )
        .unwrap();
        drop(self);
        let mut inputs = inputs.into_iter();
        let encoded = probabilities
            .map(|probs| encode_packed(inputs.next().unwrap(), &probs, usize::MAX).unwrap());
        finish_batch(raw, encoded)
    }

    pub(crate) fn decode(mut self, payload: &[u8], mut raw: &mut [u8]) -> io::Result<()> {
        let mut decoders = batch_decoders(payload)?;
        let raw_len = raw.len();
        let mut outputs = std::array::from_fn::<_, 4, _>(|i| {
            raw.split_off_mut(..stream_len(raw_len, i)).unwrap()
        });
        batch_bytes(
            &mut self.neural,
            &mut self.streams,
            std::array::from_fn(|i| outputs[i].len()),
            |i, byte_index, stream, neural| {
                let byte = code_byte(stream, byte_index, neural, |_, p1, _| {
                    decoders[i].decode_bit(p1).map_err(invalid_batch_rans)
                })?;
                outputs[i][byte_index] = byte;
                Ok::<_, io::Error>(byte)
            },
        )?;
        for decoder in decoders {
            decoder.finish().map_err(invalid_batch_rans)?;
        }
        Ok(())
    }
}

fn invalid_batch_rans(_: trit_rans::Error) -> io::Error {
    super::invalid("invalid batched SSM rANS payload")
}

fn batch_decoders(payload: &[u8]) -> io::Result<[RansDecoder<'_>; 4]> {
    let bad_frame = || super::invalid("invalid batched SSM stream lengths");
    let (lengths, mut tail) = payload.split_at_checked(12).ok_or_else(bad_frame)?;
    let [a, b, c] = *lengths.as_chunks::<4>().0.first_chunk::<3>().unwrap();
    let mut decoder = |length| {
        let lane = tail.split_off(..length).ok_or_else(bad_frame)?;
        RansDecoder::new(lane).map_err(invalid_batch_rans)
    };
    let a = decoder(u32::from_be_bytes(a) as usize)?;
    let b = decoder(u32::from_be_bytes(b) as usize)?;
    let c = decoder(u32::from_be_bytes(c) as usize)?;
    Ok([a, b, c, RansDecoder::new(tail).map_err(invalid_batch_rans)?])
}

fn stream_len(raw_len: usize, lane: usize) -> usize {
    raw_len / 4 + usize::from(lane < raw_len % 4)
}

fn batch_bytes<E>(
    model: &mut BatchedTernarySsm,
    streams: &mut [BatchStream; 4],
    lengths: [usize; 4],
    mut code: impl FnMut(usize, usize, &mut BatchStream, bool) -> Result<u8, E>,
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
                let neural = stream.fast.start_byte(&stream.baseline);
                if neural {
                    stream.fast.neural.predictor_mut().0 = model.distributions()[lane];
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
    stream: &mut BatchStream,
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
        let bit = stream
            .fast
            .step(&mut stream.baseline, &ctx, neural, |p1, base| {
                code(bits_seen, p1, base)
            })?;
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
        let mut baseline = Pipeline::new(Order1::new());
        let (_, encoded) =
            pipeline.encode_with_baseline(&mut baseline, raw, &mut Vec::new(), &mut Vec::new());
        let expected = b"!dbz";
        assert_eq!(pipeline.neural.predictor().updates, expected);
        assert_eq!(pipeline.neural.predictor().predicts, expected.len());

        let mut decoded = [0; 14];
        pipeline
            .decode(&mut baseline, &encoded, &mut decoded)
            .unwrap();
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
        let (base, encoded) = fast.encode_with_baseline(&mut baseline, &raw, &mut p, &mut q);
        assert_eq!(base, expected);
        assert_eq!(baseline.encode(&raw, &mut p), expected);
        let mut decoded = vec![0; raw.len()];
        fast.decode(&mut baseline, &encoded, &mut decoded).unwrap();
        assert_eq!(decoded, raw);
    }

    #[test]
    fn batched_encode_preserves_the_baseline() {
        let model = crate::SsmWeights::parse(crate::FAST_WEIGHTS).unwrap();
        let weights = BatchedSsmWeights::new(model.clone());
        let mut baseline = Pipeline::new(Order1::new());
        let mut p = Vec::new();
        let raw = b"abcde\x00abcde\x80z and then abcde\x00abcde\x80z".repeat(3);
        for len in [raw.len(), 0, 3, raw.len() - 1] {
            let input = &raw[..len];
            let expected = baseline.encode(input, &mut p);
            let (base, encoded) = BatchPipeline::new(&weights, len).encode(input);
            assert_eq!(
                base.as_ref(),
                (expected.len() < input.len() && expected.len() <= encoded.len())
                    .then_some(&expected)
            );
            let shared = encode_batch_sharing_prefix(&model, input);
            assert_eq!(shared.0, base);
            assert_eq!(shared.1, if base.is_some() { &[][..] } else { &encoded });
            assert_eq!(
                encode_batch_independently(&model, input),
                (base, encoded.clone())
            );
            let mut decoded = vec![0; len];
            BatchPipeline::new(&weights, len)
                .decode(&encoded, &mut decoded)
                .unwrap();
            assert_eq!(decoded, input);
            decoded.fill(0);
            decode_batch_independently(&model, &encoded, &mut decoded).unwrap();
            assert_eq!(decoded, input);
        }
    }

    #[test]
    fn packed_probabilities_preserve_rans_bytes_and_respect_the_limit() {
        let raw: Vec<u8> = (0..=255).collect();
        let probs: Vec<u16> = (0..raw.len() * 8)
            .map(|i| 1 + ((i * 3713) % 4095) as u16)
            .collect();
        let packed: Vec<_> = probs
            .as_chunks::<8>()
            .0
            .iter()
            .map(|p| PackedByte::new(|i| p[usize::from(i)]))
            .collect();
        let expected = encode_probabilities(&raw, &probs);
        assert_eq!(
            encode_packed(&raw, &packed, expected.len()).as_ref(),
            Some(&expected)
        );
        assert!(encode_packed(&raw, &packed, expected.len() - 1).is_none());
    }
}
