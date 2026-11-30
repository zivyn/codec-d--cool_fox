//! The title's imports of `XboxBvhBuilder.dll`, bound to the counter of `victory_gpu::bvhcalls` when
//! `VICTORY_BVH_CALLS=1` asks for it (bound as before otherwise, and for every other export).

use victory_loader::{ImportResolver, Provenance, Resolution};
use victory_pe::ImportSymbol;

/// The title's structure builder library.
const BUILDER_DLL: &str = "XboxBvhBuilder.dll";

/// Resolves through `inner`, then binds the builder's exports that are counted to their wrappers.
pub struct BuilderWatch<'a> {
    pub inner: &'a dyn ImportResolver,
}

impl ImportResolver for BuilderWatch<'_> {
    fn resolve(&self, dll: &str, symbol: &ImportSymbol) -> Resolution {
        let found = self.inner.resolve(dll, symbol);
        if !dll.eq_ignore_ascii_case(BUILDER_DLL) {
            return found;
        }
        if let (
            &Resolution::Found {
                address,
                provenance: Provenance::Title,
            },
            ImportSymbol::Name { name, .. },
        ) = (&found, symbol)
            && let Some(wrapper) = victory_gpu::bvhcalls::hook(name, address)
        {
            return Resolution::Found {
                address: wrapper,
                provenance: Provenance::Title,
            };
        }
        found
    }
}
