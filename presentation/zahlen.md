# Zahlen der Präsentation und ihre Quellen

> **TL;DR:** Jede Zahl auf den Folien, den Backup-Folien und die wichtigsten aus den Sprechernotizen mit Quelldatei,
> Abschnitt und Laufnummer, damit sie sich vor dem Vortrag prüfen lässt. Bedienung der
> Präsentation: [README.md](README.md); gepflegter Projektstatus: [next-steps.md §0](../next-steps.md).

Abkürzungen: **CL** = [`closed_loop.csv`](../latex/figures/daten/closed_loop.csv),
**Gate** = [`gate_mse_haende.csv`](../latex/figures/daten/gate_mse_haende.csv),
**Chronik** = [`diagnose-chronik.md`](../docs/ergebnisse/diagnose-chronik.md),
**Ergebnisse** = [`docs/ergebnisse/README.md`](../docs/ergebnisse/README.md) (Tabelle „auf einen Blick“).
Die Diagramme lesen ihre Werte direkt aus den CSVs unter `latex/figures/daten/`
(eingebettet über `tools/build_assets.py`), es gibt dort keine abgetippten Zahlen.

## Folien

| St. | Zahl auf der Folie | Quelle | Lauf |
|---|---|---|---|
| 2 | drei Würfel · 4 Kamerabilder | Ausarbeitung Kap. 1 (`latex/chapters/01_einleitung.tex`), Kap. 2 | — |
| 2 | „stack three block“ · 28 Gelenkziele · drei Ziele der Arbeit | Ausarbeitung Kap. 1.1, Kap. 3.1 (Datensatz-Schnittstelle) | — |
| 3 | 301 Episoden, Split 240 / 61 | Ausarbeitung Kap. 1; [train-test-split.md](../docs/training/train-test-split.md) | ab Lauf 3 |
| 3 | N1.6 und N1.7, Checkpoints nicht austauschbar | [CLAUDE.md](../CLAUDE.md) (Projektüberblick) | — |
| 3 | 4 Kameras: 2 Kopf, 2 Handgelenk | `Simulation/camera_reference/dataset_cam_*.png` | — |
| 4 | LeRobot v3.0 → v2.1 | Ausarbeitung Kap. 3 und 6 (`05b_cosmos.tex`, Pipeline-Abbildung) | — |
| 5 | 267 ms, 4 Bilder + 28 Gelenkwinkel, 16 × 28 Ziele, 8 ausgeführt, ~88 ms | Ausarbeitung Kap. 3.3 (Policy-Server); [inferenz-optimierung.md](../docs/simulation/inferenz-optimierung.md) | — |
| 6 | Val-MSE 0,00482 (N1.6 @44 000), 0,00512 (N1.7 @35 000), n. s. | [`val_mse_lauf3_lauf4.csv`](../latex/figures/daten/val_mse_lauf3_lauf4.csv); [lauf4-n17-vergleich.md §5](../docs/ergebnisse/lauf4-n17-vergleich.md#5-nachgeschärfter-vergleich-20-episoden--750-steps-volle-länge) | 3, 4 |
| 6 | 1,6× schneller · n = 20 Test-Episoden × 750 Schritte | Ergebnisse (Zeile „Training“); CSV-README | 3, 4 |
| 7 | Szene aus Lauf 70 | Chronik [Läufe 70/71](../docs/ergebnisse/diagnose-chronik.md#läufe-7071-szene-ans-echtbild-angleichen-kamera-mischung) | 70 |
| 8 | 16/20 erreicht, 0/20 angehoben (N1.6 @44 000, 20 × 120 s) | CL, Zeile 82; Chronik [Lauf 82](../docs/ergebnisse/diagnose-chronik.md#lauf-82-closed-loop-n16-44000-szene-aus-lauf-70) | 82 |
| 8 | N1.7: 7/20 erreicht, 0/20 angehoben | CL, Zeile 81 | 81 |
| 8 | RoboCasa 47,7 % gegen veröffentlichte 47,8 % | [basismodell-referenz-eval.md](../docs/ergebnisse/basismodell-referenz-eval.md); Ausarbeitung Kap. 5.2 | — |
| 9 | ~3 cm je Seite zu weit innen | Chronik [Lauf 62](../docs/ergebnisse/diagnose-chronik.md#lauf-62-versatz-sweep--die-würfel-liegen-3-cm-zu-weit-innen) | 62 |
| 9 | 1/16 ohne Korrektur (Würfellage aus dem Bild, Lauf 57; so auch Zusammenfassung der Ausarbeitung); im Sweep dy = 0 zusätzlich 0/24 | [`orakel_versatz_lauf62.csv`](../latex/figures/daten/orakel_versatz_lauf62.csv) | 57, 62 |
| 9 | 6/20 = 30 % (KI 12–54 %) mit Korrektur | Chronik [Lauf 69](../docs/ergebnisse/diagnose-chronik.md#lauf-69-orakel-auf-dem-korrigierten-layout) | 69 |
| 9 | Heatmap k/8 je Versatz | `orakel_versatz_lauf62.csv` | 62 |
| 10 | ×13 (N1.6 vision-v2 @30 000), ×36 (N1.7 @44 000) | Chronik [Läufe 63–68](../docs/ergebnisse/diagnose-chronik.md#läufe-6368-ursache-des-versatzes-bild-ablation-sim-bilder-im-open-loop); Ergebnisse (Zeile „Blocker 2“) | 65, 66 |
| 10 | −40 % / −18 %, bleibt ×8 / ×29 | Ergebnisse (Zeile „Blocker 2“); next-steps §0 | 70 |
| 11 | Mischung 15 % (0,15) | next-steps §0; [co-training.md](../docs/training/co-training.md) | 73–76 |
| 11 | Sim-Fehler halbiert (N1.6), auf 18–30 % (N1.7) | Gate; next-steps §0 | 80, 83, 86, 92 |
| 11 | N1.6 Echtbild +50–60 % | Gate (0,0014 → 0,0021–0,0023); next-steps §0 | 80, 83 |
| 11 | Diagrammwerte, 3 Seeds, alle @44 000 | Gate, Zeilen „N1.6 vision-v2 @44000“, „C N1.6 cube4 @44000“, „N1.7 vision-v1 @44000“, „D N1.7 cube4 @44000“ | 80, 83, 92 |
| 12 | 2/60 = 3 % angehoben (KI 0,4–11,5 %) | CL, Zeile 88+97; Chronik [Lauf 97](../docs/ergebnisse/diagnose-chronik.md#lauf-97-closed-loop-des-besten-kandidaten-auf-allen-60-testlagen) | 88, 97 |
| 12 | 73 % der Demo-Fingerspanne, p = 5 · 10⁻⁶ | Ergebnisse (Zeile „Vorregistriertes Gate“); next-steps §0 | 96 |
| 12 | gegen 0/20 ohne Co-Training nicht trennbar | Ergebnisse (Zeile „Co-Training, Closed Loop“) | 82 |
| 12 | Standbild Lauf 88, Ep. 5, t = 80 s | [CSV-README](../latex/figures/daten/README.md), Bildtabelle | 88 |
| 12 | vorher 25 % der Demo-Spanne (0,52 / 2,094 rad) | Ausarbeitung Tab. „Vorregistriertes Gate“ (Kap. 5.5.4), Demo-Spanne Kap. 3.4 | 96 |
| 13 | ohne Co-Training 16 / 17 / 0 / 0 von 20 | CL, Zeile 82 (`reached`, `touched`, `lifted_clear`, `stacked`) | 82 |
| 13 | mit Co-Training 58 / 60 / 2 / 0 von 60 | CL, Zeile 88+97 | 88, 97 |
| 13 | 5-cm- gegen 4-cm-Würfel | Chronik [Lauf 88](../docs/ergebnisse/diagnose-chronik.md#lauf-88-closed-loop-co-training-n16-cube4-mit-4-cm-würfeln): „Protokoll wie Lauf 82, zusätzlich `SIM_CUBE_EDGE=0.04`“ | 82, 88 |
| 14 | Pipeline lief einmal komplett, Training steht aus | next-steps §0 (Cosmos); Ausarbeitung Kap. 6 | — |
| 15 | gestapelt 0 · 20–60 Episoden | CL (`stacked` überall 0); Ausarbeitung Kap. 7 | alle |
| 15 | Nächste Schritte | [next-steps.md §2](../next-steps.md), Punkte 3, 4, 5, 7 | — |
| 16 | April bis Oktober, Monatsschritte (Projekt bis November) | Ausarbeitung Kap. 8.1 (Tabelle Projektverlauf) | — |
| 16 | Mietkarten bis Juli, ~100 € privat; KISSKI ab Mai (4× A100); IKR ab Juli (2× RTX PRO 6000); N1.7-Pfad August (19.08.) | Ausarbeitung Kap. 2.3 (Rechenumgebungen), Kap. 8.3 | — |
| 17 | Kameras 95–137° falsch ausgerichtet; Becken 0,85 statt 0,764 m; Korrektur 24.08. | Ausarbeitung Kap. 8.2 | 34 |
| 17 | Würfel 3 cm zu weit innen | Chronik Lauf 62 | 62 |
| 18 | SigLIP-Abstand 0,22 (echt–echt 0,27) | Ausarbeitung Kap. 8.5; Chronik Lauf 22 | 22, 65, 66 |
| 19 | Laborbuch mit Läufen 1–97 | [diagnose-chronik.md](../docs/ergebnisse/diagnose-chronik.md) (höchste Laufnummer 97) | — |


## Backup-Folien (B1–B6, URL #21–#26)

| Folie | Zahl | Quelle |
|---|---|---|
| B1 | Port 5555, 480 × 640, 16 × 28, 8 Ziele / 267 ms, 74 ms / ~88 ms / bis 188 ms, Timeout 20 s | Ausarbeitung Kap. 3.3; [inferenz-optimierung.md](../docs/simulation/inferenz-optimierung.md) |
| B2 | Stufen-Schwellen (4 cm, 30 % von 2,094 rad, 1 cm, 2 cm, 3 cm, 0,05 m/s), Kippen +1,04 / +1,83 cm, KI 0–17 % und 0,4–11,5 % | Ausarbeitung Kap. 3.4 (Tab. Bewertungsstufen), Kap. 7.1, 7.3 |
| B3 | Spannen Median/Min/Max je Modell (Diagramm) | CL, Zeilen „96“ |
| B3 | Lauf 34: 0,58 rad; p = 0,001 / 5 · 10⁻⁶ / 0,07; Demo-Spanne 2,094 rad | Ausarbeitung Kap. 5.5.4 (Tab. Vorregistriertes Gate); next-steps §0 |
| B4 | Modelle A–D, Läufe 3, 4, 73–76, HF-Repos; 187 Episoden, 29 890 Frames, Mischung 0,15 | Ausarbeitung Kap. 2.5, Kap. 3.2 (Checkpoint-Schnittstelle) |
| B5 | 8 / 12 GB eigene Karten, ≥ 24 GB für GR00T, 4 × A100 80 GB, H100 94 GB, 48 h, 2 × RTX PRO 6000 | Ausarbeitung Kap. 2.3 (Tab. Rechenumgebungen) |
| B6 | Arbeitsteilung | Ausarbeitung Kap. 1.4 (Tab. Arbeitspakete) |

## Sprechernotizen

| St. | Zahl | Quelle | Lauf |
|---|---|---|---|
| 5 | Antwortzeit 88 ms gegen Budget 267 ms | Ausarbeitung Kap. 3.3 | — |
| 6 | 7 h 53 min gegen 12 h 27 min; N1.7 bei 10 000 / 20 000 signifikant besser | Ergebnisse, Eintrag lauf4-n17-vergleich.md | 4 |
| 8 | RoboCasa 47,7 % gegen 47,8 % erwartet | [basismodell-referenz-eval.md](../docs/ergebnisse/basismodell-referenz-eval.md) | — |
| 9 | Orakel ohne Korrektur 1/16; 5/8 bei dy = 3 cm | Ergebnisse (Zeile „Blocker 1“); `orakel_versatz_lauf62.csv` | 57–62 |
| 10 | ×17 für N1.6 @44 000 im Gate-Protokoll | Ergebnisse (Zeile „Blocker 2“) | 80 |
| 11 | je 187 Render-Episoden | next-steps §2, Punkt 00 | 72 |
| 12 | 1,53 rad gegen 0,52 rad (ohne Renderdaten) | Chronik, Lauf-Tabelle Zeile 96 | 96 |
| 14 | 2 Quell-Episoden × 3 Varianten, ~65 GB Grafikspeicher | next-steps §0; Ausarbeitung Kap. 6 | — |
| 15 | 95-%-Intervall bis 17 % bei 0/20 | Ausarbeitung Kap. 7 (`06_grenzen.tex`) | — |
| 16 | eigene Karten 8 / 12 GB, GR00T ≥ 24 GB; 44 000 Schritte in 8–12 h | Ausarbeitung Kap. 2.3, Kap. 8.3 | 1–4 |
| 18 | Referenz ~0 bis Lauf 56 | Ausarbeitung Kap. 8.5 | 57, 62 |
