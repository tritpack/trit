//! Contract for the LZ77 match predictor.

pub trait MatchModel: trit_ssm::BitModel {
    fn match_len(&self) -> usize;
}
