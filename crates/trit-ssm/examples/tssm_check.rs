use std::{env, fs, io};
use trit_ssm::tssm::Tssm;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let path = env::args_os()
        .nth(1)
        .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "usage: tssm_check FILE"))?;
    let model = Tssm::parse(&fs::read(path)?)?;
    println!("config: {:?}", model.config());
    print!("sha256: ");
    for byte in model.weights_hash() {
        print!("{byte:02x}");
    }
    println!();
    Ok(())
}
