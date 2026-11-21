use trit_ssm::tssm::Tssm;

#[path = "../../../tests/fixtures/v02.rs"]
mod fixtures;

#[test]
fn loader_rejects_corruption_with_specific_errors() {
    let valid = Tssm::parse(fixtures::TINY).unwrap();
    assert_eq!(valid.to_bytes(), fixtures::TINY);
    for (name, bytes, expected) in fixtures::corrupt_weights() {
        let error = Tssm::parse(&bytes).unwrap_err();
        assert!(error.to_string().contains(expected), "{name}: {error}");
    }
}
