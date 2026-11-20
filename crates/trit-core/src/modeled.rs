use std::io;

use trit_lz::{HashMatchModel, MatchModel};
use trit_rans::{BitDecoder, BitEncoder, RansDecoder, RansEncoder};
use trit_ssm::{
    BitCtx, BitModel, ByteToBit, DEFAULT_LEARNING_RATE, MIXER_CONTEXTS, Mixer, Order0, Order1,
    Order2, mixer_context,
};

pub(crate) struct Pipeline {
    order0: Order0,
    order2: Order2,
    order1: ByteToBit<Order1>,
    matches: HashMatchModel,
    mixer: Mixer<4>,
    probabilities: Vec<u16>,
}

impl Pipeline {
    pub(crate) fn new() -> Self {
        Self {
            order0: Order0::new(),
            order2: Order2::new(Order2::DEFAULT_TABLE_BITS),
            order1: ByteToBit::new(Order1::new()),
            matches: HashMatchModel::new(),
            mixer: Mixer::new(MIXER_CONTEXTS, DEFAULT_LEARNING_RATE),
            probabilities: Vec::new(),
        }
    }

    fn reset(&mut self) {
        self.order0.reset();
        self.order2.reset();
        self.order1.reset();
        self.matches.reset();
        self.mixer.reset();
    }

    fn step<E>(
        &mut self,
        ctx: &BitCtx,
        code: impl FnOnce(u16) -> Result<bool, E>,
    ) -> Result<bool, E> {
        self.mixer
            .set_context(mixer_context(ctx.bits_seen, self.matches.match_len()));
        self.mixer.add_prob(self.order0.p1(ctx));
        self.mixer.add_prob(self.order2.p1(ctx));
        self.mixer.add_prob(self.order1.p1(ctx));
        self.mixer.add_prob(self.matches.p1(ctx));
        let bit = code(self.mixer.mix())?;
        self.mixer.update(bit);
        self.order0.update(bit);
        self.order2.update(bit);
        self.order1.update(bit);
        self.matches.update(bit);
        Ok(bit)
    }

    pub(crate) fn encode(&mut self, raw: &[u8]) -> Vec<u8> {
        self.reset();
        let mut probabilities = std::mem::take(&mut self.probabilities);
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
                self.step(&ctx, |p1| {
                    probabilities.push(p1);
                    Ok::<_, std::convert::Infallible>(byte & (0x80 >> bits_seen) != 0)
                })
                .unwrap();
            }
        }
        let mut encoder = RansEncoder::with_capacity(raw.len());
        for (index, &p1) in probabilities.iter().enumerate().rev() {
            BitEncoder::encode_bit(
                &mut encoder,
                p1,
                raw[index / 8] & (0x80 >> (index % 8)) != 0,
            )
            .unwrap();
        }
        self.probabilities = probabilities;
        encoder.finish()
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
                    .step(&ctx, |p1| BitDecoder::decode_bit(&mut decoder, p1))
                    .map_err(error)?;
                *byte = (*byte << 1) | u8::from(bit);
            }
        }
        decoder.finish().map_err(error)
    }
}
