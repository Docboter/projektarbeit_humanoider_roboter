# 3D-Präsentation „Die Reise eines Griffs“

> **TL;DR:** Kurzanleitung zur interaktiven Abschlusspräsentation (Three.js, offline): Aufbau,
> starten, Tasten, Übersicht und Backup-Folien, Sprechermodus, Lite-Modus, Assets neu bauen. Wie man ein PDF erzeugt, steht in
> [export.md](export.md); woher jede Zahl auf den Folien stammt, in [zahlen.md](zahlen.md).

31 Stationen (46 Schritte, Zeitplan ~29 min) in einer durchgehenden 3D-Szene: der Unitree G1 mit
DEX3-Händen am Tisch, umgeben vom Kreislauf Datensatz → Training → Simulation, der sich im Closed
Loop schließt. Ab Station 13 teilt sich der G1 in einen Real- (Bernstein) und einen Sim-Zwilling
(Cyan). Folientext steht als HTML-Ebene über der Szene, Details in den Sprechernotizen.
Dahinter liegen 6 Backup-Folien für die Fragerunde (B1–B6, siehe unten).

| Teil | Stationen |
|---|---|
| Projektorganisation | 1 Titel · 2 Aufgabe · 3 Gliederung · 4 Plan · 5 Hardware · 6 Rechenumgebungen · 7 Team · 8 Werkzeuge |
| Training | 9 Bausteine · 10 Pipeline (zwei Images) · 11 Open/Closed Loop · 12 Training |
| Simulation und Diagnose | 13 Spaltung · 14 Würfellage: Problem · 15 Würfellage: Rekonstruktion · 16 Null Griffe · 17 Eingrenzen · 18 Würfelversatz · 19 Domain-Gap |
| Gegenmaßnahme | 20 Co-Training · 21 Erste Griffe · 22 Stufen · 23 Closed-Loop-Videos · 24 Cosmos |
| Rückblick | 25 Grenzen · 26 Verlauf · 27 Stille Fehler · 28 Lessons Learned · 29 Fazit · 30 Quellen · 31 Abschluss |
| Backup | B1 Regelkreis · B2 Bewertungsstufen · B3 Vorregistriertes Gate · B4 Modelle · B5 Rechenumgebungen · B6 Arbeitsteilung |

Bei Zeitnot lassen sich 24 (Cosmos), 26 (Verlauf) und 27 (Fehler) überspringen (Zahl + Enter),
zusammen knapp 3 min.

## Starten

- **Doppelklick** auf `index.html` (Chrome, Edge oder Chromium). Alles liegt lokal, kein Netz nötig.
- Oder als lokaler Server, falls der Browser `file://` einschränkt:

  ```bash
  cd presentation && python3 -m http.server 8000   # dann http://localhost:8000
  ```

Getestet mit Chromium 1.63 (Playwright) bei 1920×1080 und 1280×720. Auf einer Intel-UHD-iGPU
(Raptor Lake) läuft die Szene in 1920×1080 mit rund 120 fps (Bildschirm-Obergrenze), höchstens
~150 Draw-Calls; Messung mit `?fps=1`.

## Tasten

| Taste | Wirkung |
|---|---|
| → · Leertaste · Bild ↓ · Klick | nächster Schritt |
| ← · Bild ↑ · Rechtsklick | vorheriger Schritt |
| Zahl + Enter | zu Station springen (z. B. `1` `2` Enter) |
| Pos1 / Ende | erste Station / Ende des Hauptteils (Ende zweimal: letzte Backup-Folie) |
| O | Übersicht aller Stationen und Backup-Folien als Kacheln, Klick springt |
| B (oder Punkt) | schwarzer Bildschirm |
| F | Vollbild |
| P | Sprecheransicht im zweiten Fenster |
| H | Tastenhilfe |

Der Vorher/Nachher-Regler in Station 13 lässt sich mit der Maus ziehen, ohne weiterzuschalten.

## URL-Schalter

| Schalter | Wirkung |
|---|---|
| `#12`, `#12.1` | Station 12, Schritt 2 (die URL folgt beim Blättern); Backup-Folien `#32`–`#37` |
| `?lite=1` | statt 3D die vorgerenderten Standbilder aus `assets/lite/` (für schwache Rechner) |
| `?fps=1` | Bildrate oben rechts |
| `?still=1` | ohne Kamerafahrten (wie `prefers-reduced-motion`) |
| `?speaker=1` | Sprecheransicht direkt (normal: Taste P) |

Ist im Betriebssystem „Bewegung reduzieren“ aktiv, ersetzt die Präsentation Kamerafahrten durch
kurze Überblendungen.

## Backup-Folien

Stationen mit `backup: true` in `js/stations.js` stehen hinter den Quellen. Sie tragen die
Seitenzahl „Backup B1“ …, zählen nicht im Fortschrittsbalken und nicht im Zeitplan der
Sprecheransicht. Erreichbar über die Übersicht (Taste O), Ende-Taste zweimal oder `#32`–`#37`.

## Sprecheransicht

Taste **P** öffnet ein zweites Fenster mit den Notizen der aktuellen Station (mit Zeitangabe und
markierten Klicks), der Uhr gegen den Zeitplan sowie Standbildern des aktuellen und des nächsten
Schritts. Pfeiltasten und Knöpfe dort steuern das Hauptfenster. Die Uhr startet beim ersten
Weiterschalten, „Uhr neu“ setzt sie zurück. Pop-up-Blocker für die Datei ggf. erlauben.

## Aufbau

| Pfad | Inhalt |
|---|---|
| `index.html`, `css/style.css` | Bühne 1920×1080 (skaliert), Overlay, Sprecheransicht |
| `js/stations.js` | **Inhalt:** Folientext, Notizen, Zeiten, Kameras, 3D-Zustand je Schritt, Backup-Folien; Titeldaten in `META` (Datum dort eintragen) |
| `js/world.js` | 3D-Szene: Zwillinge, Pipeline-Pfad, Monitore, Balken, Säulen, Animationen |
| `js/robot.js` | G1-Gelenkbaum, Handschluss, CCD-IK für die Arme |
| `js/charts.js` | SVG-Diagramme aus den eingebetteten CSVs, Schema Open/Closed Loop |
| `js/app.js`, `js/speaker.js` | Navigation, Tasten, Übersicht, Backup-Zählung, Lite, Export-Hooks; Sprecherfenster |
| `assets/robot.js`, `images.js`, `data.js` | eingebettetes Robotermodell, Bilder, Messdaten (generiert) |
| `assets/video/` | Closed-Loop-Videos für Station 23 (WebM/VP9, zugeschnitten, vierfach beschleunigt) mit Standbild; Quelle und Befehl siehe unten |
| `assets/lite/` | Standbilder je Schritt (generiert, für `?lite=1` und die Sprechervorschau) |
| `vendor/` | three.js r159 (MIT), Schrift Inter (SIL OFL 1.1) mit Lizenzen |
| `tools/` | Generatoren und Export (siehe unten) |

Die Assets sind als `<script>`-Dateien eingebettet, weil Chrome über `file://` weder ES-Module
noch Bilder für WebGL-Texturen lädt. Die Konsole meldet, dass `three.min.js` veraltet ist; das ist
erwartet (r159 ist die letzte Version mit klassischem Skript-Build).

## Assets neu bauen

Nur nötig, wenn sich Quellen ändern; die Ergebnisse sind eingecheckt.

```bash
python3 presentation/tools/build_assets.py      # Bilder + CSVs -> assets/images.js, data.js
uv run --no-project --with trimesh --with fast-simplification --with numpy \
  python presentation/tools/build_robot.py      # URDF (data/unitree_ros) -> assets/robot.js
cd presentation/tools && npm install && cd -    # einmalig für Export und Standbilder
node presentation/tools/export_pdf.mjs --lite   # PDF + assets/lite/ neu erzeugen
```

Nach Änderungen an Text oder Kameras `export_pdf.mjs --lite` erneut laufen lassen, damit Lite-Modus
und Sprechervorschau stimmen. Das Robotermodell stammt aus dem Submodul `data/unitree_ros`
(`g1_29dof_with_hand.urdf`, BSD-3-Clause), vereinfacht auf ~55 000 Dreiecke.

## Closed-Loop-Videos

Station 23 spielt zwei Aufzeichnungen aus Isaac Lab ab (Episode 1 = Testlage 240): Lauf 95
(N1.6, Co-Training 5 cm, @40 000) und Lauf 89 (N1.7, Modell A, @44 000). Die Rohvideos
(`presentation/run-videos/*/episode_0001.mp4`, 640×480, 120 s) sind wie alle `*.mp4` nicht
eingecheckt. Eingecheckt sind die daraus erzeugten WebM-Dateien (VP9 läuft auch in Chromium ohne
H.264-Codec, etwa im Export):

```bash
cd presentation
ffmpeg -i run-videos/cl_cotrain_v3_cube5_40000_scene70_dy3/episode_0001.mp4 -an \
  -vf "crop=288:216:200:90,scale=768:576:flags=lanczos,setpts=PTS/4" -r 30 \
  -c:v libvpx-vp9 -b:v 0 -crf 36 -row-mt 1 assets/video/cl_n16_lauf95_ep1.webm
ffmpeg -ss 12.5 -i assets/video/cl_n16_lauf95_ep1.webm -frames:v 1 -q:v 4 assets/video/cl_n16_lauf95_ep1.jpg
# analog: cl_cotrain_v3_cube5_n17_scene70_dy3 -> cl_n17_lauf89_ep1
```

Im Export (`?capture=1`) zeigen die Videos ihr Standbild (`poster`), sonst starten beide beim
Betreten der Station gemeinsam von vorn und laufen in Schleife.
