# TEST CASE 1 — Dune Part Two

## Input A

G:\4K Sort\Dune Part Two (2024)\HDR\Dune.Part.Two.2024.2160p.BluRay.REMUX.DV.HDR.ENG.LATINO.DDP5.1.H265.MP4-BEN.THE.MEN.mp4

- 4K
- Dolby Vision
- HDR
- BT.2020
- DD+

## Input B

G:\4K Sort\Dune.Part.Two.2024.UHD.BluRay.2160p.TrueHD.Atmos.7.1.DV.HEVC.REMUX-FraMeSToR.mkv

- 4K
- HDR10
- BT.2020
- TrueHD Atmos
- FraMeSToR REMUX

## Expected Logic

Likely **Input B stronger baseline** due to FraMeSToR remux reputation + TrueHD Atmos + clean remux container.

Check if app incorrectly overvalues DV in Input A.

---

# TEST CASE 2 — Jurassic World Rebirth

## Input A

G:\4K Sort\Jurassic World Rebirth (2025)\In - Jurassic World Rebirth 2025 2160p iT WEB-DL DDP5.1 Atmos x265-TBMovies.mkv

- 4K SDR
- BT.709
- iTunes WEB-DL

## Input B

G:\4K Sort\Jurassic.World.Rebirth.2025.Hybrid.2160p.WEB-DL.DV.HDR.DDP5.1.Atmos.H265-AOC.mkv

- Hybrid
- DV + HDR10+
- BT.2020

## Expected Logic

Input B should likely win if hybrid properly built.

Check if app recognizes SDR vs HDR difference intelligently.

---

# TEST CASE 3 — No Country for Old Men

## Input A

G:\4K Sort\No Country for Old Men (2007)\No.Country.for.Old.Men.2007.UHD.BluRay.2160p.DTS-HD.MA.5.1.DV.HEVC.REMUX-FraMeSToR.mkv

- REMUX
- DV
- DTS-HD

## Input B

G:\4K Sort\No.Country.For.Old.Men.2007.Criterion.DV.2160p.UHD.BluRay.x265.HEVC.DTSHD.MA-SARTRE.mkv

- Criterion encode
- x265 encode

## Expected Logic

Input A should usually win unless Criterion source restoration materially improves image.

Check if encode wrongly beats remux.

---

# TEST CASE 4 — Weapons

## Input A

G:\4K Sort\Weapons (2025)\Weapons.2025.Hybrid.2160p.UHD.Blu-ray.Remux.DV.HDR10plus.HEVC.TrueHD.Atmos.7.1-CiNEPHiLES.mkv

- Hybrid remux
- DV + HDR10+
- TrueHD Atmos

## Input B

G:\4K Sort\Weapons (2025) (2160p UHD BluRay x265 10bit DV HDR r00t).mkv

- x265 encode
- DV HDR

## Expected Logic

Input A should strongly win unless files are visually identical.

Check if app correctly identifies remux superiority.

---

# TEST CASE 5 — Rush

## Input A

G:\4K Sort\Rush (2013)\Better - Backed up\Rush 2013 2160p UHD Blu-ray Remux HEVC DV TrueHD 7.1 Atmos-HDT.mkv

- REMUX
- DV
- TrueHD Atmos

## Input B

G:\4K Sort\Rush (2013)\Rush (2013).mkv

- Unknown source

## Expected Logic

Input A should likely win.

Check if unknown file somehow beats confirmed remux.

---

# TEST CASE 6 — One Battle After Another

## Input A

G:\4K Sort\One Battle After Another (2025)\One.Battle.After.Another.2025.2160p.iTunes.WEB-DL.DDP.5.1.Atmos.HDR10+.H.265-DreamHD.mkv

- iTunes WEB-DL
- HDR10+

## Input B

G:\4K Sort\One.Battle.After.Another.2025.2160p.AMZN.WEB-DL.DV.HDR10+.MULTi[Ben The Men].mkv

- Amazon WEB-DL
- DV + HDR10+

## Expected Logic

Likely close match. Could be tie.

Check if app over-favors Dolby Vision labels.