# ISL data and signer grouping

The two ISL targets are **Hello** and **Thank you**. The latter uses both hands. The unfamiliar-sign control is the INCLUDE label *Alright*, normalized to *okay* by the downstream collection.

Advaith Sridhar, Rohith Gandhi Ganesan, Pratyush Kumar and Mitesh M. Khapra published INCLUDE in 2020. The selected recordings are licensed under CC BY 4.0. The download script selects only the INCLUDE rows from a pinned revision of the 40-word aggregate. Its other source collections are excluded. Local reference videos are resized, muted encodings of training clips. [Original dataset](https://zenodo.org/records/4010759) · [Normalized collection](https://huggingface.co/datasets/Angirekula/isl-isolated-40words/tree/7bdd9f3664fda0290009c5e75a9339607325b958) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)

The source filenames identify takes. They do not establish stable signer IDs. For this three-gloss subset we manually grouped the six recurring recording setups across the three words using consecutive takes, clothing, backdrop, and camera position. All takes from one group go into the same split. Groups A, D and E are training, B is validation, and C and F are held out for testing. These are locally annotated recording groups. Independent participant IDs from the publisher are unavailable, so complete signer disjointness cannot be independently certified. The manifest and the explicit group assignments in the download script make this limitation auditable.

Three test and two validation short resting excerpts were cut from the matching split. They sample lowered hands with the signer still visible. Unknown controls show an actual different two-handed sign. The idle counts measure per-clip activations over short intervals.

Run `python -m scripts.fetch_include` to regenerate the manifest, reference clips and idle excerpts. Camera footage from the user is never used by this downloader.
