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
| 4 | geplante Arbeitspakete, drei Personen | Ausarbeitung Kap. 1.4 (Tab. „Geplante Arbeitspakete“) | — |
| 5 | eigene Karten 8 / 12 GB, GR00T ≥ 24 GB; Mietkarten April–Juli, ~100 € privat; KISSKI ab Mai ohne RT-Kerne; IKR ab Juli, Isaac Sim 6.0; zwei Monate ohne sichtbaren Fortschritt | Ausarbeitung Kap. 2.3, Kap. 8.1 und 8.3 | — |
| 6 | Tabelle Rechenumgebungen (wie B5): 8 / 12 GB, ≥ 24 GB, 4 × A100 80 GB, H100 94 GB, 48 h, 2 × RTX PRO 6000 | Ausarbeitung Kap. 2.3 (Tab. Rechenumgebungen) | — |
| 7 | ab Ende Mai / Juni, Treffen 1–2 × pro Woche, gemeinsam an einem Rechner | Angabe der Projektgruppe (nicht in der Ausarbeitung) | — |
| 8 | 97 Läufe im Laborbuch | [diagnose-chronik.md](../docs/ergebnisse/diagnose-chronik.md) (höchste Laufnummer 97) | — |
| 9 | 301 Episoden, Split 240 / 61 | Ausarbeitung Kap. 1; [train-test-split.md](../docs/training/train-test-split.md) | ab Lauf 3 |
| 9 | N1.6 und N1.7, Checkpoints nicht austauschbar | [CLAUDE.md](../CLAUDE.md) (Projektüberblick) | — |
| 9 | 4 Kameras: 2 Kopf, 2 Handgelenk | `Simulation/camera_reference/dataset_cam_*.png` | — |
| 10 | LeRobot v3.0 → v2.1 | Ausarbeitung Kap. 3 und 6 (`05b_cosmos.tex`, Pipeline-Abbildung) | — |
| 10 | zwei Images: Training (CUDA 12.8) und Simulation (Isaac Lab 3.0 / Isaac Sim 6.0, mit Policy-Server) | [schnittstellen.md](../docs/schnittstellen.md) (Tabelle Images); `Training/Dockerfile:38`, `Simulation/Dockerfile.standalone:48` | — |
| 11 | 267 ms, 4 Bilder + 28 Gelenkwinkel, 16 × 28 Ziele, 8 ausgeführt, ~88 ms | Ausarbeitung Kap. 3.3 (Policy-Server); [inferenz-optimierung.md](../docs/simulation/inferenz-optimierung.md) | — |
| 12 | Val-MSE 0,00482 (N1.6 @44 000), 0,00512 (N1.7 @35 000), n. s. | [`val_mse_lauf3_lauf4.csv`](../latex/figures/daten/val_mse_lauf3_lauf4.csv); [lauf4-n17-vergleich.md §5](../docs/ergebnisse/lauf4-n17-vergleich.md#5-nachgeschärfter-vergleich-20-episoden--750-steps-volle-länge) | 3, 4 |
| 12 | 1,6× schneller · n = 20 Test-Episoden × 750 Schritte | Ergebnisse (Zeile „Training“); CSV-README | 3, 4 |
| 12 | 44 000 Schritte, 4 × A100, 240 / 61 Episoden, 7 h 53 min gegen 12 h 27 min | Ausarbeitung Tab. „Trainingsläufe“ (Kap. 5.1); Ergebnisse (Zeile „Training“) | 3, 4 |
| 13 | Szene aus Lauf 70 | Chronik [Läufe 70/71](../docs/ergebnisse/diagnose-chronik.md#läufe-7071-szene-ans-echtbild-angleichen-kamera-mischung) | 70 |
| 14 | keine Objektposen im Datensatz; Greifpunkt-Minimum im Median bei 50 % der Episode; Fingerkuppen-Anker 4–11 cm daneben | [wuerfellage-rekonstruktion.md §1–2](../docs/simulation/wuerfellage-rekonstruktion.md); [Befund Lauf 35](../docs/archiv/wuerfellage-rekonstruktion-lauf35-befund.md) | 35 |
| 15 | HSV-Schwellen, Mindestfläche 120 px, Würfelebene z = 0,895 m; 0,3–0,4 cm gegen bekannte Lagen; Kameras auf 1,17 cm einig; Gierwinkel 110/180 | [wuerfellage-rekonstruktion.md §3, §6](../docs/simulation/wuerfellage-rekonstruktion.md); Ausarbeitung Kap. 3 (Sim-Eingaben) | — |
| 16 | 16/20 erreicht, 0/20 angehoben (N1.6 @44 000, 20 × 120 s) | CL, Zeile 82; Chronik [Lauf 82](../docs/ergebnisse/diagnose-chronik.md#lauf-82-closed-loop-n16-44000-szene-aus-lauf-70) | 82 |
| 16 | N1.7: 7/20 erreicht, 0/20 angehoben | CL, Zeile 81 | 81 |
| 17 | RoboCasa 47,7 % (veröffentlicht 47,8 %); Demo-Replay 1/16; Closed Loop 0/20; Hand-Fehler ×13 | [basismodell-referenz-eval.md](../docs/ergebnisse/basismodell-referenz-eval.md); Ausarbeitung Kap. 5.2–5.4; CL, Zeile 82 | 57, 66, 82 |
| 18 | ~3 cm je Seite zu weit innen | Chronik [Lauf 62](../docs/ergebnisse/diagnose-chronik.md#lauf-62-versatz-sweep--die-würfel-liegen-3-cm-zu-weit-innen) | 62 |
| 18 | 1/16 ohne Korrektur (Würfellage aus dem Bild, Lauf 57; so auch Zusammenfassung der Ausarbeitung); im Sweep dy = 0 zusätzlich 0/24 | [`orakel_versatz_lauf62.csv`](../latex/figures/daten/orakel_versatz_lauf62.csv) | 57, 62 |
| 18 | 6/20 = 30 % (KI 12–54 %) mit Korrektur | Chronik [Lauf 69](../docs/ergebnisse/diagnose-chronik.md#lauf-69-orakel-auf-dem-korrigierten-layout) | 69 |
| 18 | Heatmap k/8 je Versatz | `orakel_versatz_lauf62.csv` | 62 |
| 19 | ×13 (N1.6 vision-v2 @30 000), ×36 (N1.7 @44 000) | Chronik [Läufe 63–68](../docs/ergebnisse/diagnose-chronik.md#läufe-6368-ursache-des-versatzes-bild-ablation-sim-bilder-im-open-loop); Ergebnisse (Zeile „Blocker 2“) | 65, 66 |
| 19 | −40 % / −18 %, bleibt ×8 / ×29 | Ergebnisse (Zeile „Blocker 2“); next-steps §0 | 70 |
| 19 | Hand-MSE echt 0,0020, Sim 0,0269 (N1.6 @30 000, 8 Episoden) | Chronik [Lauf 66](../docs/ergebnisse/diagnose-chronik.md#läufe-6368-ursache-des-versatzes-bild-ablation-sim-bilder-im-open-loop) | 66 |
| 19 | schwarzes Bild 0,0338 (N1.6 @30 000, 9 Test-Episoden) | Chronik Lauf 65, Tabelle „Bild-Ablation“ | 65 |
| 20 | Mischung 15 % (0,15) | next-steps §0; [co-training.md](../docs/training/co-training.md) | 73–76 |
| 20 | Sim-Fehler halbiert (N1.6), auf 18–30 % (N1.7) | Gate; next-steps §0 | 80, 83, 86, 92 |
| 20 | N1.6 Echtbild +50–60 % | Gate (0,0014 → 0,0021–0,0023); next-steps §0 | 80, 83 |
| 20 | Diagrammwerte, 3 Seeds, alle @44 000 | Gate, Zeilen „N1.6 vision-v2 @44000“, „C N1.6 cube4 @44000“, „N1.7 vision-v1 @44000“, „D N1.7 cube4 @44000“ | 80, 83, 92 |
| 20 | Sim-Fehler (4-cm-Bilder) N1.6 0,0221 → 0,0104 (−53 %), N1.7 0,0666 → 0,0123 (−82 %); Echtbild N1.6 0,0014 → 0,0021 | Gate, Zeilen „N1.6 vision-v2 @44000“, „C N1.6 cube4 @44000“, „N1.7 vision-v1 @44000“, „D N1.7 cube4 @44000“ | 80, 83, 92 |
| 20 | jedes siebte Beispiel aus der Simulation (Mischung 0,15), 187 Episoden | Ausarbeitung Kap. 5.5.1 | 72 |
| 21 | 2/60 = 3 % angehoben (KI 0,4–11,5 %) | CL, Zeile 88+97; Chronik [Lauf 97](../docs/ergebnisse/diagnose-chronik.md#lauf-97-closed-loop-des-besten-kandidaten-auf-allen-60-testlagen) | 88, 97 |
| 21 | 73 % der Demo-Fingerspanne, p = 5 · 10⁻⁶ | Ergebnisse (Zeile „Vorregistriertes Gate“); next-steps §0 | 96 |
| 21 | gegen 0/20 ohne Co-Training nicht trennbar | Ergebnisse (Zeile „Co-Training, Closed Loop“) | 82 |
| 21 | Standbild Lauf 88, Ep. 5, t = 80 s | [CSV-README](../latex/figures/daten/README.md), Bildtabelle | 88 |
| 21 | vorher 25 % der Demo-Spanne (0,52 / 2,094 rad) | Ausarbeitung Tab. „Vorregistriertes Gate“ (Kap. 5.5.4), Demo-Spanne Kap. 3.4 | 96 |
| 21 | 60 Punkte: 60 berührt, 2 angehoben | CL, Zeile 88+97 (`touched` 60, `lifted_clear` 2) | 88, 97 |
| 22 | ohne Co-Training 16 / 17 / 0 / 0 von 20 | CL, Zeile 82 (`reached`, `touched`, `lifted_clear`, `stacked`) | 82 |
| 22 | mit Co-Training 58 / 60 / 2 / 0 von 60 | CL, Zeile 88+97 | 88, 97 |
| 22 | 5-cm- gegen 4-cm-Würfel | Chronik [Lauf 88](../docs/ergebnisse/diagnose-chronik.md#lauf-88-closed-loop-co-training-n16-cube4-mit-4-cm-würfeln): „Protokoll wie Lauf 82, zusätzlich `SIM_CUBE_EDGE=0.04`“ | 82, 88 |
| 23 | Videos Episode 1 (Testlage 240), 120 s, vierfach beschleunigt; Lauf 95 (N1.6 cube5 @40 000) und Lauf 89 (N1.7 cube5 @44 000): je 20/20 erreicht, 0/20 `lifted_clear` | CL, Zeilen 89 und 95; Chronik [Lauf 89](../docs/ergebnisse/diagnose-chronik.md#lauf-89-closed-loop-co-training-n17-cube5), Läufe 94/95 | 89, 95 |
| 24 | Pipeline lief einmal komplett, Training steht aus | next-steps §0 (Cosmos); Ausarbeitung Kap. 6 | — |
| 25 | gestapelt 0 · 20–60 Episoden | CL (`stacked` überall 0); Ausarbeitung Kap. 7 | alle |
| 25 | Nächste Schritte | [next-steps.md §2](../next-steps.md), Punkte 3, 4, 5, 7 | — |
| 26 | April bis Oktober, Monatsschritte (Projekt bis November) | Ausarbeitung Kap. 8.1 (Tabelle Projektverlauf) | — |
| 26 | Mietkarten bis Juli, ~100 € privat; KISSKI ab Mai (4× A100); IKR ab Juli (2× RTX PRO 6000); N1.7-Pfad August (19.08.) | Ausarbeitung Kap. 2.3 (Rechenumgebungen), Kap. 8.3 | — |
| 27 | Kameras 95–137° falsch ausgerichtet; Becken 0,85 statt 0,764 m; Korrektur 24.08. | Ausarbeitung Kap. 8.2 | 34 |
| 27 | Würfel 3 cm zu weit innen | Chronik Lauf 62 | 62 |
| 28 | SigLIP-Abstand 0,22 (echt–echt 0,27) | Ausarbeitung Kap. 8.5; Chronik Lauf 22 | 22, 65, 66 |
| 29 | Laborbuch mit Läufen 1–97 | [diagnose-chronik.md](../docs/ergebnisse/diagnose-chronik.md) (höchste Laufnummer 97) | — |
| 29 | Sim2Real-Gap: 3 cm Würfelversatz, Hand-Fehler ×13 | wie Stationen 18 und 19 | 62, 66 |


## Backup-Folien (B1–B6, URL #32–#37)

| Folie | Zahl | Quelle |
|---|---|---|
| B1 | Port 5555, 480 × 640, 16 × 28, 8 Ziele / 267 ms, 74 ms / ~88 ms / bis 188 ms, Timeout 20 s | Ausarbeitung Kap. 3.3; [inferenz-optimierung.md](../docs/simulation/inferenz-optimierung.md) |
| B2 | Stufen-Schwellen (4 cm, 30 % von 2,094 rad, 1 cm, 2 cm, 3 cm, 0,05 m/s), Kippen +1,04 / +1,83 cm | Ausarbeitung Kap. 3.4 (Tab. Bewertungsstufen), Kap. 7.1, 7.3 |
| B3 | Spannen Median/Min/Max je Modell (Diagramm) | CL, Zeilen „96“ |
| B3 | Lauf 34: 0,58 rad; p = 0,001 / 5 · 10⁻⁶ / 0,07; Demo-Spanne 2,094 rad | Ausarbeitung Kap. 5.5.4 (Tab. Vorregistriertes Gate); next-steps §0 |
| B4 | Modelle A–D, Läufe 3, 4, 73–76, HF-Repos; 187 Episoden, 29 890 Frames, Mischung 0,15 | Ausarbeitung Kap. 2.5, Kap. 3.2 (Checkpoint-Schnittstelle) |
| B5 | 8 / 12 GB eigene Karten, ≥ 24 GB für GR00T, 4 × A100 80 GB, H100 94 GB, 48 h, 2 × RTX PRO 6000 | Ausarbeitung Kap. 2.3 (Tab. Rechenumgebungen) |
| B6 | Arbeitsteilung | Ausarbeitung Kap. 1.4 (Tab. Arbeitspakete) |

## Sprechernotizen

| St. | Zahl | Quelle | Lauf |
|---|---|---|---|
| 11 | Antwortzeit 88 ms gegen Budget 267 ms | Ausarbeitung Kap. 3.3 | — |
| 12 | 7 h 53 min gegen 12 h 27 min; N1.7 bei 10 000 / 20 000 signifikant besser | Ergebnisse, Eintrag lauf4-n17-vergleich.md | 4 |
| 17 | RoboCasa 47,7 % gegen 47,8 % erwartet | [basismodell-referenz-eval.md](../docs/ergebnisse/basismodell-referenz-eval.md) | — |
| 18 | Orakel ohne Korrektur 1/16; 5/8 bei dy = 3 cm | Ergebnisse (Zeile „Blocker 1“); `orakel_versatz_lauf62.csv` | 57–62 |
| 19 | ×17 für N1.6 @44 000 im Gate-Protokoll | Ergebnisse (Zeile „Blocker 2“) | 80 |
| 20 | je 187 Render-Episoden | next-steps §2, Punkt 00 | 72 |
| 21 | 1,53 rad gegen 0,52 rad (ohne Renderdaten) | Chronik, Lauf-Tabelle Zeile 96 | 96 |
| 24 | 2 Quell-Episoden × 3 Varianten, ~65 GB Grafikspeicher | next-steps §0; Ausarbeitung Kap. 6 | — |
| 25 | 95-%-Intervall bis 17 % bei 0/20 | Ausarbeitung Kap. 7 (`06_grenzen.tex`) | — |
| 26 | eigene Karten 8 / 12 GB, GR00T ≥ 24 GB; 44 000 Schritte in 8–12 h | Ausarbeitung Kap. 2.3, Kap. 8.3 | 1–4 |
| 28 | Referenz ~0 bis Lauf 56 | Ausarbeitung Kap. 8.5 | 57, 62 |
