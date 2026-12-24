# PAO and VPS data (database version 2019)

Standard OpenMX Database Ver. 2019 (`DFT_DATA19`) pseudo-atomic orbital (`.pao`) and norm-conserving pseudopotential
(`.vps`) input data files bundled as test inputs in `sphaira-rs`.

## Clean-Room Provenance and Licensing

These files are **input data distributed with OpenMX (not OpenMX source code)**. They are unmodified `.pao` and `.vps`
data tables from the OpenMX `DFT_DATA19` database (T. Ozaki and co-workers, <https://www.openmx-square.org/>), as
distributed in OpenMX 4.0 ([`dc1394/openmx4.0_gpu`](https://github.com/dc1394/openmx4.0_gpu) at commit
`3871b1f0fb880aa1ee3b3201e7f51d6bdf6c6e96`). No OpenMX source code, headers, manuals, or binaries are included or
inspected.

**Redistribution terms:** As documented in
[`shinaoka/ab-initio-common-rust-substrate`](https://github.com/shinaoka/ab-initio-common-rust-substrate/blob/34c1c3c/src/process/license.md)
at commit `34c1c3c` (`src/process/license.md`, confirmed with OpenMX principal author T. Ozaki in November 2026), the
OpenMX PAO and VPS databases may be incorporated and redistributed provided their origin (OpenMX, T. Ozaki and
co-workers, <https://www.openmx-square.org/>) is stated and related OpenMX papers are cited when results are
published.

## File Inventory

| File | Use | Size (bytes) | SHA-256 |
| --- | --- | ---: | --- |
| `PAO/H5.0.pao` | Basis table (H) | 694276 | `31b4a1bb098e57fdde6c5158596929362f304909132dc9eeb2cc389c08fbbf46` |
| `PAO/C5.0.pao` | Basis table (C) | 693573 | `03f7f3843ea89c87106a861cdee4a87d9324a948e1c41f101cc36c4b0e999934` |
| `PAO/O6.0.pao` | Basis table (O) | 696777 | `ed4df18367ad3e4229a6028583d3a2ecd103076a634db86fd5e82f7075eb1cf1` |
| `VPS/H_PBE19.vps` | Pseudopotential (H, PBE) | 168016 | `cdb7685cc3f34bd2bf81f809594bb4371728476d1a624dca291c4b9ff361c6fa` |
| `VPS/C_PBE19.vps` | Pseudopotential (C, PBE) | 333898 | `4b9c78eb72be25ca46366b8fd39c74ae7172d7db9e77b29782a42f71901b38a7` |
| `VPS/O_PBE19.vps` | Pseudopotential (O, PBE) | 223807 | `afb469c2da38c80854b1bdf7df1f6da6dc8d7c874a75f0bf7c294a96046410fc` |
