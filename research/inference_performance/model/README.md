# Block traffic model

`block_traffic.py` lists the tensor bytes that the operations around the matrix products and attention read and write
in a Krea 2 and a MiniMax H3 block, for several execution routes. Edit the tables when a route changes. The times are
bytes divided by peak bandwidth. They are not performance predictions.

`h3_lifecycle.py` applies the proposed changes to six generation regimes of MiniMax H3. Each effect has an adverse and a
favourable end and names its kind of evidence: measured, simulated, calculated or assumed. The ends are scenarios, not
bounds. It also gives break-even points for runtime LoRAs and a memory estimate of the high stage.
