use std::path::Path;

use opnca_ml::data::{audit_admiral_pk_csv, audit_phenobarb_csv};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args = std::env::args().collect::<Vec<_>>();
    let audit = match args.get(1).map(String::as_str) {
        Some("phenobarb") if args.len() == 4 => audit_phenobarb_csv(Path::new(&args[2]))?,
        Some("admiral") if args.len() == 5 => {
            audit_admiral_pk_csv(Path::new(&args[2]), Path::new(&args[3]))?
        }
        _ => {
            return Err(
                "usage: audit_external_pk phenobarb INPUT.csv REPORT.json\n       audit_external_pk admiral PC.csv EX.csv REPORT.json"
                    .into(),
            )
        }
    };
    let output = args.last().expect("validated output argument");
    std::fs::write(output, serde_json::to_vec_pretty(&audit)?)?;
    println!("external compatibility audit: {output}");
    Ok(())
}
