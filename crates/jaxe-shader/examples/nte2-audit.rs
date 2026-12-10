//! Standalone experiment: inspect raw GFX10 ISA via the production SSA
//! builder, then construct and optimize a typed shadow graph. No DXIL,
//! pipeline/cache writes, GPU initialization or game integration.

#[path = "nte2/semantic.rs"]
mod semantic;
#[path = "nte2/optimizer.rs"]
mod optimizer;
#[path = "nte2/backend.rs"]
mod backend;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if !(3..=4).contains(&args.len()) {
        return Err("usage: nte2-audit <raw-gfx10.bin> <32|64> <vgprs> [ssa-value-id]".into());
    }
    let wave64 = match args[1].as_str() {
        "32" => false, "64" => true, _ => return Err("wave size must be 32 or 64".into()),
    };
    let vgprs: u16 = args[2].parse()?;
    if vgprs > 256 { return Err("VGPR count exceeds 256".into()); }
    let bytes = std::fs::read(&args[0])?;
    let program = jaxe_shader::ir::build(&bytes, wave64, vgprs)?;
    let original = semantic::Graph::from_program(&program)?;
    let (optimized, stats) = optimizer::optimize(&original);
    println!("N_VICE_NTE2_AUDIT blocks={} instructions={} classified={} values={} optimized_values={} folded={} scalar={} scc={}",
        program.blocks.len(), original.instructions, original.classified, original.nodes.len(),
        optimized.nodes.len(), stats.folded, stats.scalar, stats.condition);
    let before = backend::Backend::compile(&original);
    let after = backend::Backend::compile(&optimized);
    let compared = backend::differential(&before, &after, 64)?;
    println!("N_VICE_NTE2_BACKEND original_slots={} optimized_slots={} uncovered={} compared_values={}",
        before.len(), after.len(), original.nodes.len().saturating_sub(before.len()), compared);
    if let Some(id) = args.get(3) {
        let v = jaxe_shader::ir::Value(id.parse()?);
        println!("{}", after.llvm_function(v).map_err(|e| format!("{e:?}"))?);
    } else if let Some(v) = after.values().last() {
        println!("LLVM scalar output available for SSA value {}", v.0);
    }
    Ok(())
}
