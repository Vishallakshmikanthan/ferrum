#![forbid(unsafe_code)]
//! Command-line entrypoint for FERRUM.
//!
//! In Phase P00, FERRUM exposes the `doctor` subcommand to probe host hardware,
//! toolchains, and the CUDA Driver API and emit a reproducible manifest.

mod doctor;

use std::path::PathBuf;
use std::process::ExitCode;

use clap::{Parser, Subcommand};
use ferrum_core::CudaProbeStatus;

/// FERRUM — local LLM inference runtime built in Rust and CUDA C++.
#[derive(Debug, Parser)]
#[command(name = "ferrum", version, about)]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(Debug, Subcommand)]
enum Commands {
    /// Inspect host hardware, toolchains, and CUDA Driver API capabilities.
    Doctor {
        /// Print the complete environment manifest as machine-readable JSON.
        #[arg(long)]
        json: bool,

        /// Write the JSON environment manifest to the specified file path.
        #[arg(long, value_name = "PATH")]
        write_manifest: Option<PathBuf>,

        /// Exit with a non-zero status code if the live CUDA GPU probe is blocked.
        #[arg(long)]
        require_gpu: bool,
    },
}

fn main() -> ExitCode {
    let cli = Cli::parse();

    match cli.command {
        Commands::Doctor {
            json,
            write_manifest,
            require_gpu,
        } => {
            let manifest = doctor::collect_manifest();

            if let Some(path) = write_manifest.as_deref()
                && let Err(err) = doctor::write_manifest_file(path, &manifest)
            {
                eprintln!("error: {err}");
                return ExitCode::FAILURE;
            }

            if json {
                match serde_json::to_string_pretty(&manifest) {
                    Ok(rendered) => println!("{rendered}"),
                    Err(err) => {
                        eprintln!("error: failed to serialize manifest to JSON: {err}");
                        return ExitCode::FAILURE;
                    }
                }
            } else {
                println!("{}", doctor::format_human_report(&manifest));
                if let Some(path) = write_manifest {
                    println!("Manifest written to: {}", path.display());
                }
            }

            if require_gpu && matches!(manifest.cuda.status, CudaProbeStatus::Blocked { .. }) {
                eprintln!("error: --require-gpu set, but CUDA probe status is BLOCKED.");
                return ExitCode::FAILURE;
            }

            ExitCode::SUCCESS
        }
    }
}
