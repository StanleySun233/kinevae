#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."
repository=https://raw.githubusercontent.com/Gavine77/TARFVAE/a7768dd0e52f3132bb34236234ebe00a1b47e09d
destination=research/vendor/tarfvae_vendor
mkdir -p "$destination"
for filename in MLP_Enc Embed Transformer_Flow; do
    curl -fsSL "$repository/layers/$filename.py" -o "$destination/$filename.py"
done
curl -fsSL "$repository/model/TarfVAE.py" |
    sed -e '/^from layers\.Transformer_EncDec import/d' \
        -e 's/^from layers\.SelfAttention_Family/from cofe.SelfAttention_Family/' \
        -e 's/^from layers\./from tarfvae_vendor./' > "$destination/TarfVAE.py"
