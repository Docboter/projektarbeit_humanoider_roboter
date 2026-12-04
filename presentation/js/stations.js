// TL;DR: Inhalt der Präsentation: 31 Stationen + 6 Backup-Folien mit Folientext, Sprechernotizen,
// Zeitplan, Quellen und 3D-Zustand je Schritt. Jede Zahl ist in presentation/zahlen.md belegt.
(function () {
  'use strict';

  const META = {
    title: 'Fine-Tuning von NVIDIA GR00T für humanoide Roboter-Manipulation',
    sub: 'Unitree G1 mit DEX3-Händen · Würfel stapeln',
    authors: 'Maximilian Berger · Matthias Späth · Luca Mücke',
    advisor: 'Betreuer: Prof. Dr. Matthias Lorenzen',
    school: 'Hochschule für angewandte Wissenschaften Kempten',
    date: '', // z. B. '24.11.2026' – leer = nicht angezeigt
  };

  // Abstand der beiden Welten (m) und Kurzschreibweisen für Kameras
  const S1 = 2.6; // nach der Spaltung
  const S2 = 1.9; // nach dem Co-Training
  const S3 = 1.35; // Fazit
  const cam = (pos, target, fov, shift) => ({ pos, target, fov, shift });
  const img = (k) => (window.PRES_IMAGES || {})[k] || '';

  // Tabelle der Rechenumgebungen: im Hauptteil (Station 'rechnen') und als Backup B5
  const rechenTabelle = () => `
        <table class="btable">
          <tr><th>Eigene Rechner</th><td>RTX 4070 Laptop (8 GB), RTX 5070 (12 GB) · Entwicklung, erste Container-Tests · für GR00T (≥ 24 GB) nicht ausreichend</td></tr>
          <tr><th>Mietkarten</th><td>vast.ai, trooper.ai · erste Trainings- und Sim-Versuche · ~100 € privat bezahlt</td></tr>
          <tr><th>KISSKI (GWDG)</th><td>4 × A100 80 GB, H100 94 GB · SLURM, Apptainer, max. 48 h je Job · Training, Open Loop · ab Mai, Zugang bis Dezember 2026</td></tr>
          <tr><th>IKR-Server</th><td>2 × RTX PRO 6000 (Blackwell) · Simulation, Gate, Rendering · ab Juli, geteilt, häufig VRAM voll</td></tr>
        </table>
        <p class="bnote">Isaac Sim braucht RT-Kerne: A100 und H100 haben keine, die Simulation läuft daher nie auf KISSKI · Blackwell erzwang Isaac Sim 6.0</p>`;

  const stations = [
    // ---------- Projektorganisation ----------
    {
      id: 'titel',
      kicker: 'Projektarbeit',
      layout: 'title',
      time: 40,
      steps: 1,
      html: () => `
        <img class="logo" src="${img('logo')}" alt="Logo Hochschule Kempten">
        <h1 class="title">${META.title}</h1>
        <p class="subtitle">${META.sub}</p>
        <p class="authors">${META.authors}</p>
        <p class="meta">${META.advisor}${META.date ? ' · ' + META.date : ''}</p>`,
      state: () => ({ orbit: { c: [0, 0.95, 0.35], r: 3.3, h: 1.85, speed: 0.07, phase: 0.6, shift: 0.16 } }),
      source: '',
      notes: `(0:40) Begrüßung und Vorstellung. Thema unserer Projektarbeit ist das Fine-Tuning des Vision-Language-Action-Modells NVIDIA GR00T für den humanoiden Roboter Unitree G1 mit DEX3-Händen; die Aufgabe ist das Stapeln von drei Würfeln.
Vorab zum Ergebnis: Ein vollständiger Stapel gelingt in der Simulation nicht. Wir zeigen, wie Training und Bewertung aufgebaut sind, welche zwei Ursachen wir für das Scheitern gemessen haben und welche Gegenmaßnahme erste Griffe liefert.`,
    },
    {
      id: 'aufgabe',
      capture: 4.4, // s Simulationszeit bis zum Standbild (Export)
      kicker: 'Aufgabenstellung',
      time: 60,
      steps: 1,
      html: () => `
        <h2>Von Bild und Sprache zur Gelenkbewegung</h2>
        <p class="lede">GR00T bildet Kamerabilder und eine Sprachanweisung direkt auf Gelenkziele ab. Ziel: Der G1 stapelt drei Würfel ohne explizit programmierte Bewegung.</p>
        <p class="tag">Animation des Zielzustands, keine Messung</p>
        <div class="flow">
          <span class="chip real">4 Kamerabilder</span><span class="plus">+</span><span class="chip">„stack three block“</span>
          <span class="arrow">→</span><span class="chip strong">GR00T (VLA)</span><span class="arrow">→</span><span class="chip">28 Gelenkziele</span>
        </div>
        <div class="goals-mini"><span>Ziele der Arbeit</span><em><b>1</b>reproduzierbares Fine-Tuning</em> <em><b>2</b>Bewertung ohne Roboter</em> <em><b>3</b>dokumentierte Übergabe</em></div>`,
      state: () => ({
        cam: cam([0.9, 1.55, 2.3], [0, 1.0, 0.35], 38, 0.18),
        anim: { real: 'stack' },
        restart: true,
      }),
      source: 'Kap. 1 der Ausarbeitung · Animation zeigt das Ziel, keine Messung',
      notes: `(1:00) GR00T ist ein Vision-Language-Action-Modell: Eingabe sind vier Kamerabilder, der aktuelle Gelenkzustand und eine Aufgabenbeschreibung, Ausgabe sind Gelenkziele für Arme und Hände – insgesamt 28 Werte je Zeitschritt.
NVIDIA hat das Modell auf Daten vieler Roboter vortrainiert. Wir passen es per Fine-Tuning mit einigen hundert Demonstrationen an den G1 und an die Stapelaufgabe an. Die Animation zeigt den Zielzustand, keine Messung.
Ein physischer G1 stand uns nicht zur Verfügung. Daraus ergeben sich die drei Ziele der Arbeit: ein reproduzierbares Fine-Tuning, eine Bewertung ohne Roboter, die erklärt, ob und warum das Modell die Aufgabe löst, und eine dokumentierte Übergabe. Im Fazit kommen wir auf diese drei Ziele zurück.`,
    },
    {
      id: 'fahrplan',
      kicker: 'Gliederung',
      time: 30,
      steps: 1,
      html: () => `
        <h2>Gliederung</h2>
        <ol class="agenda">
          <li><b>Projektorganisation</b><span>Ausgangslage, Rechenumgebungen, Zusammenarbeit</span></li>
          <li class="real"><b>Training</b><span>Datensatz, Pipeline, Ergebnis auf Echtbildern</span></li>
          <li class="sim"><b>Simulation</b><span>Aufbau, Würfellage, Diagnose zweier Ursachen</span></li>
          <li class="sim"><b>Gegenmaßnahme</b><span>Co-Training, Closed-Loop-Ergebnisse</span></li>
          <li><b>Rückblick</b><span>Grenzen, Lessons Learned, Fazit</span></li>
        </ol>`,
      state: () => ({ cam: cam([0.15, 1.4, 2.75], [0, 1.3, 0.25], 38, 0.2) }),
      source: 'Aufbau wie Kap. 1.3 der Ausarbeitung',
      notes: `(0:30) Der Vortrag hat fünf Teile. Zuerst die Projektorganisation: Ausgangslage, die verfügbaren Rechenumgebungen und unsere Zusammenarbeit.
Danach das Training und seine Bewertung auf echten Bildern, anschließend der Aufbau der Simulation, einschließlich der Rekonstruktion der Würfellage, und die Diagnose der zwei Ursachen für fehlende Griffe. Es folgen die Gegenmaßnahme Co-Training und zum Schluss Grenzen, Lessons Learned und Fazit.`,
    },
    {
      id: 'ausgangslage',
      kicker: 'Ausgangslage · April',
      time: 40,
      steps: 1,
      html: () => `
        <h2>Geplant: drei getrennte Arbeitspakete</h2>
        <p class="lede">Jedes Paket mit einer verantwortlichen Person, parallel bearbeitet. Erfahrung mit Docker, Isaac Sim und dem Fine-Tuning großer Modelle war kaum vorhanden.</p>
        <div class="team3">
          <div><b>Infrastruktur</b><span>Container, Zugang zu Rechnern, Ablage</span><em>Maximilian Berger</em></div>
          <div class="real"><b>Training</b><span>Datensatz, Fine-Tuning, Checkpoints</span><em>Luca Mücke</em></div>
          <div class="sim"><b>Simulation</b><span>Szene in Isaac Lab, Test im Regelkreis</span><em>Matthias Späth</em></div>
        </div>`,
      state: () => ({ cam: cam([0.15, 1.4, 2.75], [0, 1.3, 0.25], 38, 0.2) }),
      source: 'Kap. 1.4 der Ausarbeitung (geplante Arbeitspakete) · Kap. 8.1',
      notes: `(0:40) Im April haben wir die Arbeit in drei Pakete mit je einer verantwortlichen Person aufgeteilt: Infrastruktur mit Containern und Rechenzugang, das Training und die Simulation in Isaac Lab.
Die drei Stränge sollten parallel laufen. Mit Docker, Isaac Sim und dem Fine-Tuning großer Modelle hatten wir zu Beginn kaum Erfahrung.
Bevor die Pakete inhaltlich vorankamen, mussten wir allerdings eine grundlegendere Frage klären: auf welcher Hardware das Projekt überhaupt laufen kann.`,
    },
    {
      id: 'hardware',
      kicker: 'Projektverlauf · Hardware',
      time: 60,
      steps: 1,
      html: () => `
        <h2>Die Hardware bestimmte die ersten zwei Monate</h2>
        <div class="cards4 hw">
          <div class="grey"><i>April</i><b>Eigene Rechner</b><span>8 bzw. 12 GB Grafikspeicher; GR00T benötigt mindestens 24 GB. Isaac Sim lief unter Windows nicht.</span></div>
          <div class="grey"><i>April – Juli</i><b>Gemietete GPUs</b><span>Erste Versuche auf vast.ai und trooper.ai, rund 100 € privat finanziert.</span></div>
          <div><i>ab Mai</i><b>KISSKI-Cluster</b><span>Zuverlässig für das Training, aber ohne Rendering: Den Karten fehlen RT-Kerne.</span></div>
          <div class="sim"><i>ab Juli</i><b>IKR-Server</b><span>Erstmals Simulation möglich, jedoch geteilt und häufig ausgelastet. Die Blackwell-Karten erforderten Isaac Sim 6.0.</span></div>
        </div>
        <p class="note on hw-note">April bis Juni: kaum inhaltlicher Fortschritt.</p>`,
      state: () => ({ cam: cam([-2.2, 1.9, 3.3], [-0.9, 1.0, 0.3], 38, 0.0) }),
      source: 'Kap. 2.3 (Rechenumgebungen), Kap. 8.1 und 8.3 (Verlauf, Ressourcen) der Ausarbeitung',
      notes: `(1:00) Unsere eigenen Rechner haben 8 bzw. 12 GB Grafikspeicher. GR00T benötigt schon bei kleinster Batchgröße 24 GB, und Isaac Sim lief unter Windows nicht. Seit Mai arbeiten wir deshalb durchgängig unter Linux in Docker-Containern.
Erste Versuche liefen auf gemieteten GPUs bei vast.ai und trooper.ai, finanziert mit rund 100 Euro aus eigener Tasche.
Ab Mai stand der KISSKI-Cluster der GWDG zur Verfügung. Er eignet sich gut für das Training, kann aber nicht rendern, weil A100 und H100 keine RT-Kerne besitzen. Die Simulation lief deshalb erst ab Juli auf dem IKR-Server; dieser ist geteilt und häufig ausgelastet, und seine Blackwell-Karten haben im August den Wechsel auf Isaac Sim 6.0 erzwungen.
In Summe brachten die ersten zwei Monate kaum inhaltlichen Fortschritt. Die nächste Folie fasst zusammen, welche Umgebung wir am Ende wofür eingesetzt haben.`,
    },
    {
      id: 'rechnen',
      kicker: 'Rechenumgebungen',
      time: 45,
      steps: 1,
      layout: 'table',
      html: () => `
        <h2>Training auf KISSKI, Simulation auf dem IKR-Server</h2>${rechenTabelle()}`,
      state: () => ({ cam: cam([-2.2, 1.9, 3.3], [-0.9, 1.0, 0.3], 38, 0.0) }),
      source: 'Kap. 2.3 der Ausarbeitung (Rechenumgebungen)',
      notes: `(0:45) Diese Aufteilung gilt für den Rest des Projekts. Die eigenen Rechner dienen der Entwicklung und ersten Container-Tests. Trainiert wird auf KISSKI mit vier A100 über SLURM und Apptainer; ein Job darf höchstens 48 Stunden laufen.
Simulation, das visuelle Gate und das Rendern der Co-Training-Daten laufen auf dem IKR-Server mit zwei RTX PRO 6000. Der Grund für die Trennung sind die RT-Kerne: Isaac Sim braucht sie, A100 und H100 haben keine.
Diese Trennung prägt auch die Software – Training und Simulation laufen in getrennten Containern. Zunächst aber zur Frage, wie wir als Team auf diese Lage reagiert haben.`,
    },
    {
      id: 'zusammen',
      kicker: 'Projektorganisation · ab Ende Mai',
      time: 60,
      steps: 2,
      html: (k) => `
        <h2>Von getrennten Paketen zur gemeinsamen Bearbeitung</h2>
        <p class="lede">Training und Simulation sind zu eng gekoppelt, um sie getrennt zu entwickeln.</p>
        <div class="dep">
          <span class="chip real">Training</span>
          <div class="dep-arrows"><span>Checkpoint zum Testen →</span><span>← Renderdaten, Rückmeldung</span></div>
          <span class="chip sim">Simulation</span>
          <p>Beide teilen sich dieselben knappen GPU-Ressourcen – das erfordert laufende Abstimmung.</p>
        </div>
        <ol class="together ${k >= 1 ? 'on' : 'off'}">
          <li><b>1–2 Arbeitstreffen pro Woche</b> alle drei vor Ort</li>
          <li><b>Probleme gemeinsam analysieren</b> vor der Implementierung</li>
          <li><b>Gemeinsam an einem Rechner implementieren</b> Fehler fallen früher auf oder entstehen gar nicht</li>
        </ol>`,
      state: () => ({ cam: cam([0.9, 1.55, 2.3], [0, 1.0, 0.35], 38, 0.26) }),
      source: 'Kap. 1.4 der Ausarbeitung (tatsächliche Arbeitsteilung) · Erfahrung der Projektgruppe',
      notes: `(1:00) Ende Mai haben wir die ursprüngliche Aufteilung aufgegeben, weil die Pakete zu eng gekoppelt waren: Das Training braucht die Simulation, um ein Modell zu bewerten; die Simulation braucht Checkpoints und liefert ihrerseits Renderdaten und Rückmeldung an das Training. Hinzu kommt, dass beide dieselben knappen GPU-Ressourcen nutzen.
[Klick] Seitdem treffen wir uns ein- bis zweimal pro Woche zu dritt. Probleme analysieren wir gemeinsam, bevor implementiert wird, und implementiert wird zu großen Teilen gemeinsam an einem Rechner. Dadurch sind viele Fehler früher aufgefallen oder gar nicht erst entstanden.
Damit diese Arbeitsweise nachvollziehbar bleibt, haben wir einige Werkzeuge eingeführt.`,
    },
    {
      id: 'werkzeuge',
      kicker: 'Projektorganisation · Werkzeuge',
      time: 50,
      steps: 1,
      html: () => `
        <h2>Werkzeuge für Nachvollziehbarkeit</h2>
        <div class="cards4 hw">
          <div><b>Laborbuch</b><span>Jede Messung als nummerierter Lauf mit Annahme, Konfiguration und Ergebnis – 97 Läufe.</span></div>
          <div><b>Ein Repository</b><span>Code, Anleitungen und Ergebnisse an einem Ort; jede Dokumentationsseite beginnt mit einer Kurzfassung.</span></div>
          <div class="sim"><b>Einheitlicher Einstieg: ./run.sh</b><span>Menügeführter Zugang zu allen Abläufen; gibt den entsprechenden Direktbefehl aus.</span></div>
          <div class="sim"><b>KI-Assistenz</b><span>Claude Code in VS Code, mit projektspezifischen Anweisungen im Repository.</span></div>
        </div>`,
      state: () => ({ cam: cam([-2.2, 1.9, 3.3], [-0.9, 1.0, 0.3], 38, 0.0) }),
      source: 'Kap. 1.3, 3 und 8.4 der Ausarbeitung · docs/ergebnisse/diagnose-chronik.md',
      notes: `(0:50) Vier Werkzeuge haben die Zusammenarbeit getragen.
Das Laborbuch: Jede Messung erhält eine Laufnummer mit Annahme, Konfiguration und Ergebnis, bis Oktober 97 Läufe. Erweist sich eine Annahme später als falsch, lässt sich genau sagen, welche Ergebnisse betroffen sind.
Ein gemeinsames Repository mit der gesamten Dokumentation; jede Seite beginnt mit einer Kurzfassung.
./run.sh als einheitlicher Einstieg: Ein Menü führt zu jedem Ablauf und gibt den entsprechenden Direktbefehl aus. Das ist auch der Einstieg für Nachfolger.
Und KI-Assistenz: Code, Auswertungen und Dokumentation sind mit Claude Code entstanden, gesteuert über Projektanweisungen im Repository.
Damit zum fachlichen Teil, zunächst zu Datensatz und Modell.`,
    },
    // ---------- Training ----------
    {
      id: 'bausteine',
      kicker: 'Training · Daten und Modell',
      time: 60,
      steps: 1,
      html: () => `
        <h2>301 Demonstrationen, zwei Modelle, vier Kameras</h2>
        <p class="lede">Öffentlicher Teleoperationsdatensatz von Unitree, GR00T in den Generationen N1.6 und N1.7, vier Kamerabilder je Zeitschritt.</p>
        <div class="facts">
          <div class="fact real"><b>301</b><span>Episoden · Split 240 Training / 61 Test</span></div>
          <div class="fact"><b>N1.6 · N1.7</b><span>zwei GR00T-Generationen, Checkpoints nicht austauschbar</span></div>
          <div class="fact real"><b>4</b><span>Kameras: 2 am Kopf, 2 an den Handgelenken</span></div>
        </div>`,
      state: () => ({
        cam: cam([0.15, 1.4, 2.75], [0, 1.3, 0.25], 38, 0.2),
        show: ['monitors'],
        anim: { real: 'stack' },
      }),
      source: 'Datensatz unitreerobotics/G1_Dex3_BlockStacking_Dataset · Kap. 2',
      notes: `(1:00) Der Datensatz stammt von Unitree: 301 per Teleoperation aufgezeichnete Episoden, in denen der G1 Würfel stapelt. Seit Lauf 3 trennen wir nach Episoden: 240 für das Training, 61 bleiben für die Bewertung zurück.
Die Bilder an den Monitoren sind Originalbilder aus dem Datensatz – genau diese Eingabe sieht das Modell: zwei Kopfkameras und zwei Handgelenkkameras.
N1.6 ist unser Standardmodell; N1.7 läuft als paralleler Pfad mit neuem Vision-Language-Backbone. Die Checkpoints beider Generationen sind nicht untereinander ladbar. (Optional Sprecherwechsel: Die N1.7-Migration hat Matthias Späth umgesetzt.)
Wie aus diesen Bausteinen ein trainiertes und getestetes Modell entsteht, zeigt die Pipeline.`,
    },
    {
      id: 'pipeline',
      kicker: 'Training · Pipeline',
      time: 75,
      steps: 3,
      html: (k) => `
        <h2>Vom Datensatz zum Test in der Simulation</h2>
        <div class="imgs2">
          <div class="real"><i>Training-Image</i><b>CUDA 12.8 · GR00T</b><span>Download, Konvertierung, Fine-Tuning · lokal, vast.ai, KISSKI (Apptainer)</span></div>
          <div class="sim ${k >= 2 ? 'on' : 'off'}"><i>Simulations-Image</i><b>Isaac Lab 3.0 · Isaac Sim 6.0</b><span>Policy-Server, Closed-Loop-Bewertung, Rendering · IKR-Server</span></div>
        </div>
        <ol class="steps">
          <li class="${k >= 0 ? 'on' : ''}"><b>Daten</b> 301 Episoden von Hugging Face, LeRobot v3.0 → v2.1</li>
          <li class="${k >= 1 ? 'on' : ''}"><b>Training</b> Training-Image auf KISSKI, Checkpoint auf Hugging Face</li>
          <li class="${k >= 2 ? 'on sim' : ''}"><b>Test</b> Simulations-Image: Policy-Server und Isaac Lab</li>
        </ol>`,
      state: (k) => ({ loop: [0.17, 0.47, 0.764][k], loopFlow: true, cam: cam([0.0, 5.8, 6.5], [0.0, 0.1, 0.25], 38, 0.21), camDur: 2.4 }),
      source: 'docs/schnittstellen.md (Images) · Training/Dockerfile · Simulation/Dockerfile.standalone · Kap. 3 der Ausarbeitung',
      notes: `(1:15) Der Ring auf dem Boden stellt die Pipeline dar; Bernstein steht für reale Daten, Cyan für die Simulation. Oben die zwei Docker-Images, in die sie aufgeteilt ist.
Schritt 1: Download des Datensatzes von Hugging Face und Konvertierung vom LeRobot-Format v3.0 in das von GR00T erwartete Format v2.1.
[Klick] Schritt 2: Das Training-Image basiert auf CUDA 12.8 und enthält GR00T sowie die Trainingsskripte. Es wird ausschließlich über Umgebungsvariablen konfiguriert und läuft unverändert lokal, auf vast.ai und auf KISSKI über Apptainer. Der fertige Checkpoint wird auf Hugging Face abgelegt.
[Klick] Schritt 3: Das Simulations-Image basiert auf Isaac Lab 3.0 mit Isaac Sim 6.0 und enthält zusätzlich den GR00T-Policy-Server. Es läuft auf dem IKR-Server, lädt den Checkpoint und testet ihn in der Simulation. Die Trennung folgt aus den unterschiedlichen Abhängigkeiten und der unterschiedlichen Hardware.
Der Ring ist an dieser Stelle noch offen. Was das bedeutet, zeigt die Unterscheidung zwischen Open Loop und Closed Loop.`,
    },
    {
      id: 'messen',
      kicker: 'Bewertung · Open und Closed Loop',
      time: 60,
      steps: 2,
      html: (k) => `
        <h2>Open Loop und Closed Loop</h2>
        <div class="loopcards">
          <div class="real"><i>Open Loop</i><b>Vorhersage gegen Demonstration</b><span>Das Modell erhält Zustände einer zurückgehaltenen Aufnahme und sagt die nächsten 16 Schritte voraus. Fehler wirken nicht auf die folgenden Eingaben zurück.</span></div>
          <div class="sim ${k >= 1 ? 'on' : 'off'}"><i>Closed Loop</i><b>Ausführung im Regelkreis</b><span>Die Simulation führt die Aktionen aus und liefert neue Bilder. Fehler verändern die folgenden Beobachtungen und können sich aufsummieren.</span></div>
        </div>
        <p class="note ${k >= 1 ? 'on' : 'off'} loopnote">Abfrage alle 267 ms, Antwort nach ~88 ms – die Latenz ist nicht limitierend.</p>`,
      state: (k) => ({
        loop: k ? 1 : 0.764, loopGap: true, loopFlow: true,
        anim: { real: k ? 'probe' : 'idle' },
        cam: cam([0.0, 5.8, 6.5], [0.0, 0.1, 0.25], 38, 0.21),
      }),
      source: 'Kap. 2 (Begriffe), Kap. 3 (Policy-Server, Latenz) · docs/schnittstellen.md',
      notes: `(1:00) Für alle folgenden Ergebnisse ist ein Begriffspaar zentral.
Trainiert wird per Behavior Cloning: Das Modell lernt, zu jedem beobachteten Zustand die demonstrierte Aktion vorherzusagen. Der Trainingsfehler misst also Nachahmung, nicht Aufgabenerfolg.
Open Loop: Das Modell erhält eine zurückgehaltene Aufnahme und sagt die nächsten 16 Schritte voraus, verglichen wird mit der Demonstration. Im nächsten Schritt kommt wieder die Aufnahme, Fehler summieren sich nicht.
[Klick] Closed Loop: Die Simulation schickt Bilder und Gelenkwinkel an den Policy-Server, dieser antwortet mit 16 mal 28 Gelenkzielen; 8 davon werden ausgeführt, dann folgt die nächste Anfrage. Jede Beobachtung hängt damit von den eigenen vorherigen Aktionen ab.
Das Zeitbudget je Anfrage beträgt 267 ms, gemessen sind 88 ms; an der Latenz scheitert es also nicht. Zunächst die Open-Loop-Ergebnisse des Trainings.`,
    },
    {
      id: 'training',
      kicker: 'Training · Open-Loop-Ergebnis',
      time: 70,
      steps: 2,
      panel: 'right',
      html: (k) => `
        <h2>Auf Echtbildern: N1.6 und N1.7 gleichauf</h2>
        <div class="kpis">
          <div class="real"><b data-count="44000">44 000</b><span>Trainingsschritte je Modell</span></div>
          <div><b><em data-count="4">4</em> × A100</b><span>auf dem KISSKI-Cluster</span></div>
          <div class="real"><b>240 / 61</b><span>Episoden für Training / Test</span></div>
          <div><b>1,6 ×</b><span>kürzere Trainingszeit: N1.7 7 h 53 min, N1.6 12 h 27 min</span></div>
        </div>
        <p class="note ${k >= 1 ? 'on' : 'off'} kpinote">N1.7 konvergiert früher; die Bestwerte unterscheiden sich nicht signifikant: 0,00482 (N1.6) gegen 0,00512 (N1.7), p = 0,25.</p>
        <figure class="panel right wide">${PresCharts.valMse({ animate: true, focus: k >= 1 })}
          <figcaption>Fehler auf 20 zurückgehaltenen Test-Episoden (je 750 Schritte) · Lauf 3 (N1.6), Lauf 4 (N1.7) · kleiner ist besser</figcaption>
        </figure>`,
      state: () => ({ show: ['monitors'], anim: { real: 'stack' }, cam: cam([-2.2, 1.9, 3.3], [-0.9, 1.0, 0.3], 38, 0.0) }),
      source: 'val_mse_lauf3_lauf4.csv · docs/ergebnisse/lauf4-n17-vergleich.md §5 · Kap. 5.1',
      notes: `(1:10) Links die Eckdaten: Beide Modelle trainieren 44 000 Schritte auf vier A100 des KISSKI-Clusters, mit 240 Trainings- und 61 Testepisoden.
Rechts der Open-Loop-Fehler auf zurückgehaltenen Episoden, kleiner ist besser. N1.6 verbessert sich bis Schritt 44 000 stetig. Eine frühere Messung auf nur 6 Episoden hatte ein Optimum bei 30 000 Schritten nahegelegt; die Nachmessung mit 20 Episoden hat das widerlegt.
[Klick] N1.7 konvergiert früher – bei 10 000 und 20 000 Schritten signifikant besser –, die Bestwerte beider Modelle unterscheiden sich aber nicht signifikant. N1.7 trainiert zudem 1,6-mal so schnell.
Auf echten Bildern folgt das Modell also den Demonstrationen. Ob es die Aufgabe auch ausführen kann, zeigt erst der Closed Loop in der Simulation.`,
    },
    // ---------- Simulation ----------
    {
      id: 'sim',
      kicker: 'Simulation · Aufbau',
      time: 55,
      steps: 3,
      layout: 'top',
      html: (k) => `
        <h2>Gleiche Policy, simulierte Umgebung</h2>
        <p class="lede">Bewertet wird in Isaac Lab: Die Policy erhält gerenderte Kamerabilder und steuert den simulierten G1.</p>
        ${k >= 1 ? compare(k) : ''}`,
      state: (k) => ({ sep: S1, labels: k === 0, seam: true, scan: k === 0, cam: cam([0, 2.0, 5.2], [0, 0.75, 0.3]) }),
      source: 'latex/figures/sim/*_cam_left_high.png · Szene aus Lauf 70',
      interactive: true,
      notes: `(0:55) Ab hier teilt sich die Darstellung: links die reale Umgebung, aus der die Trainingsdaten stammen, rechts die Simulation, in der wir bewerten.
Im Closed Loop erhält die Policy gerenderte Kamerabilder und den simulierten Gelenkzustand, sendet Aktionen, und die Simulation rechnet weiter.
[Klick] Der Regler vergleicht dieselbe Kopfkamera: real gegen simuliert.
[Klick] Die angeglichene Szene aus Lauf 70: breiterer Tisch, graue Arme, korrigierte Handgelenkkamera. Sie ist näher am Echtbild, aber nicht gleich – das wird bei der Diagnose relevant.
Für einen vergleichbaren Test muss die Simulation außerdem die Startlage der Würfel aus der jeweiligen realen Episode übernehmen. Genau diese Information fehlt im Datensatz.`,
    },
    {
      id: 'wuerfel-daten',
      kicker: 'Simulation · Würfellage (1/2)',
      time: 70,
      steps: 2,
      html: (k) => `
        <h2>Der Datensatz enthält keine Würfelpositionen</h2>
        <p class="lede">Aufgezeichnet sind Kamerabilder, Gelenkzustände und Aktionen. Die Simulation benötigt für jede Episode die Startlage der drei Würfel.</p>
        <ol class="next needs">
          <li><b>Testlagen im Closed Loop</b>Startlage wie in der realen Testepisode</li>
          <li><b>Demo-Replay als Referenz</b>abgespielte Aktionen müssen die Würfel treffen</li>
          <li><b>Co-Training-Daten</b>das Sim-Bild muss zur realen Aktion passen</li>
        </ol>
        <p class="note ${k >= 1 ? 'on' : 'off'} needsnote">Zwei Ansätze über die Roboterbewegung scheiterten: Die engste Handöffnung liegt oft auf dem Transportweg, der Fingerkuppen-Anker verfehlt den Würfel um 4–11 cm.</p>`,
      state: () => ({ sep: S1, cam: cam([2.05, 1.72, 1.95], [1.2, 0.97, 0.3], 30, 0.24) }),
      source: 'docs/simulation/wuerfellage-rekonstruktion.md §1–2 · Befund Lauf 35 (docs/archiv) · Kap. 3 der Ausarbeitung',
      notes: `(1:10) Ein aussagekräftiger Test verlangt, dass die Simulation dieselbe Ausgangssituation herstellt wie die reale Episode. Der Unitree-Datensatz enthält aber keine Objektposen, nur Bilder, Gelenkzustände und Aktionen.
Die Würfellage wird an drei Stellen benötigt: als Startlage der Testepisoden im Closed Loop, für das Demo-Replay, bei dem die aufgezeichneten Aktionen die Würfel treffen müssen, und für die Co-Training-Daten. Dort ist sie am kritischsten: Liegt der Würfel im Sim-Bild an einer anderen Stelle als in der realen Aufnahme, lernt das Modell aus diesen Paaren, den Würfel zu ignorieren.
[Klick] Unsere ersten beiden Ansätze haben die Lage aus der Roboterbewegung abgeleitet. Der erste nahm den Punkt der engsten Handöffnung als Greifpunkt. Da die Hand vom Greifen bis zum Ablegen geschlossen bleibt, liegt dieses Minimum im Median bei der Hälfte der Episode, oft auf dem Transportweg. Der zweite kalibrierte über die Fingerkuppen beim Greifen; diese lagen 4 bis 11 cm neben dem Würfel.
Die Bewegung enthält die Würfellage nur indirekt. Direkt enthalten ist sie im Kamerabild.`,
    },
    {
      id: 'wuerfel-verfahren',
      kicker: 'Simulation · Würfellage (2/2)',
      time: 75,
      steps: 2,
      html: (k) => `
        <h2>Rekonstruktion aus dem ersten Kamerabild</h2>
        <ol class="steps recon">
          <li class="on"><b>Farbsegmentierung</b> rot, grün, gelb im HSV-Farbraum</li>
          <li class="on"><b>Schwerpunkt</b> größte zusammenhängende Fläche je Farbe</li>
          <li class="on"><b>Rückprojektion</b> Kamerastrahl geschnitten mit der Würfelebene z = 0,895 m</li>
          <li class="on"><b>Zwei Kameras</b> Mittel beider Kopfkameras, Gierwinkel aus der Deckfläche</li>
        </ol>
        <p class="note ${k >= 1 ? 'on' : 'off'} reconnote">Im Sim-Bild auf 0,3–0,4 cm genau, beide Kameras auf ~1,2 cm einig. Ob die reale Kamera dieselbe Pose hat, prüft dieser Test nicht.</p>
        <figure class="panel right blobs"><canvas data-blobs="real_left_high" width="640" height="480"></canvas>
          <figcaption>Schritte 1–2 im Browser auf einem Kopfkamerabild des Datensatzes berechnet, mit den Farbschwellen des Verfahrens</figcaption></figure>`,
      state: () => ({ sep: S1, cam: cam([2.05, 1.72, 1.95], [1.2, 0.97, 0.3], 30, 0.24) }),
      source: 'docs/simulation/wuerfellage-rekonstruktion.md §3, §6 · Simulation/g1_dex3_sim/extract_block_layout.py · Kap. 3.4 der Ausarbeitung',
      notes: `(1:15) Das Verfahren arbeitet auf dem ersten Bild jeder realen Episode, also vor jeder Bewegung.
Erstens: Segmentierung der drei Würfelfarben im HSV-Farbraum. Tisch und Arme scheiden über die Sättigung aus, die schwarzen Hände über die Helligkeit. Zweitens: je Farbe die größte zusammenhängende Fläche und ihr Schwerpunkt im Bild – rechts live im Browser auf einem Originalbild berechnet.
Drittens: Rückprojektion. Der Pixel definiert über das Kameramodell einen Strahl, der mit der Ebene der Würfelmitte geschnitten wird, 0,895 m über dem Boden. Viertens: Mittelung über beide Kopfkameras und Schätzung des Gierwinkels aus der Deckfläche.
[Klick] Gegen gerenderte Bilder mit bekannter Würfellage liegt der Fehler bei 0,3 bis 0,4 cm; auf 60 realen Episoden sind sich beide Kameras im Median auf 1,2 cm einig, und für 110 von 180 Würfeln ergibt sich ein belastbarer Gierwinkel.
Daraus entstehen die Testlagen der zurückgehaltenen Episoden und die Würfellagen für das Rendern der Co-Training-Daten. Eine Lücke bleibt: Ob die reale Kamera exakt dieselbe Pose hat wie die simulierte, prüft dieser Test nicht. Darauf kommen wir in der Diagnose zurück.`,
    },
    {
      id: 'null',
      capture: 3.6, // s Simulationszeit bis zum Standbild (Export)
      kicker: 'Closed Loop · Ausgangsmodelle',
      time: 45,
      steps: 1,
      html: () => `
        <h2>Würfel erreicht, aber nie angehoben</h2>
        <div class="bigstats">
          <div><b class="sim">16/20</b><span>Würfel erreicht</span></div>
          <div><b class="sim">0/20</b><span>Würfel angehoben</span></div>
        </div>
        <p class="lede small">N1.6 @44 000 ohne Co-Training, 20 Episoden à 120 s. N1.7: 7/20 erreicht, 0/20 angehoben.</p>`,
      state: () => ({
        sep: S1,
        cam: cam([1.75, 1.45, 1.75], [1.15, 0.98, 0.33], 38, 0.2),
        anim: { sim: 'miss' },
        restart: true,
      }),
      source: 'closed_loop.csv · Läufe 81, 82',
      notes: `(0:45) Das Ergebnis der beiden Ausgangsmodelle im Closed Loop: Mit N1.6 erreicht die Hand in 16 von 20 Episoden den Würfel, angehoben wird er in keiner. N1.7 schneidet noch schwächer ab.
Die Animation zeigt das typische Verhalten: Die Hand fährt zum Würfel, schließt kaum und schiebt ihn an.
Damit stellt sich die Frage, welche Komponente den Griff verhindert. Dazu haben wir die Kette systematisch eingegrenzt.`,
    },
    {
      id: 'eingrenzen',
      kicker: 'Diagnose · Eingrenzung',
      time: 60,
      steps: 1,
      html: () => `
        <h2>Vier Tests, je eine Komponente</h2>
        <p class="lede">Jeder Test prüft eine Stufe der Kette isoliert, vom Modellaufruf bis zum Regelkreis.</p>
        <ul class="checks">
          <li class="ok"><i>✓</i><b>RoboCasa-Test</b><span>Basismodell auf der Referenzaufgabe: 47,7 % (veröffentlicht 47,8 %)</span></li>
          <li class="ok"><i>✓</i><b>Open Loop (Vergleich mit dem Trainingsdatensatz)</b><span>Vorhersagen folgen den Demonstrationen</span></li>
          <li class="bad"><i>✗</i><b>Replay des Trainingsdatensatzes in der Simulation</b><span>aufgezeichnete Aktionen abgespielt: 1 von 16 hebt an <em>→ Ursache 1</em></span></li>
          <li class="bad"><i>✗</i><b>Closed Loop</b><span>0/20 angehoben; auf Sim-Bildern 13-facher Fehler der Handbewegung <em>→ Ursache 2</em></span></li>
        </ul>`,
      state: () => ({ sep: S1, cam: cam([2.05, 1.72, 1.95], [1.2, 0.97, 0.3], 30, 0.24) }),
      source: 'Kap. 5.2–5.4 der Ausarbeitung · Läufe 57, 66, 82 · docs/ergebnisse/basismodell-referenz-eval.md',
      notes: `(1:00) Statt Parameter auszuprobieren, haben wir die Kette in vier Tests zerlegt, die jeweils eine Komponente isoliert prüfen.
Erstens der RoboCasa-Test: Das nicht nachtrainierte Basismodell erreicht mit unserer Inferenzkette auf dieser Referenzaufgabe 47,7 %, veröffentlicht sind 47,8 %. Modellaufruf und Vorverarbeitung sind damit korrekt.
Zweitens der Open Loop gegen zurückgehaltene Episoden des Datensatzes: Das Modell folgt den Demonstrationen, wie im Trainingsteil gezeigt.
Drittens das Replay in der Simulation, ganz ohne Modell: Wir spielen die aufgezeichneten Aktionen des Datensatzes ab. Selbst damit wird nur in einer von 16 Episoden ein Würfel angehoben – das ist Ursache 1, ein Problem der Szene.
Viertens der Closed Loop: Hier liegt das Problem beim Modell selbst. Auf Sim-Bildern ist der Fehler der Handbewegung 13-mal so groß wie auf Echtbildern – Ursache 2. Beide Ursachen im Einzelnen.`,
    },
    {
      id: 'registrierung',
      capture: 4.0, // s Simulationszeit bis zum Standbild (Export)
      kicker: 'Ursache 1 · Würfellage',
      time: 70,
      steps: 2,
      html: (k) => `
        <h2>Die Würfel liegen je Seite rund 3 cm zu weit innen</h2>
        ${k >= 1 ? `<figure class="panel bottomleft heat">${PresCharts.heatmap()}
          <figcaption>Demo-Replay, angehoben (lifted_clear) von 8 Episoden je Versatz · Lauf 62</figcaption></figure>` : ''}`,
      state: () => ({
        sep: S1,
        cam: cam([2.05, 1.72, 1.95], [1.2, 0.97, 0.3], 30, 0.24),
        anim: { sim: 'shift' },
        show: ['shift'],
        restart: true,
      }),
      source: 'Demo-Replay mit Versatz (Lauf 62) · Läufe 57–62, 69 (KI 12–54 %)',
      notes: `(1:10) Zur ersten Ursache. Im Demo-Replay greift die Hand regelmäßig einige Zentimeter neben den rekonstruierten Würfel, bei beiden Händen spiegelbildlich. Wir haben die Würfel deshalb systematisch verschoben und das Replay jeweils erneut abgespielt.
[Klick] Ohne seitliche Korrektur wird in keiner von 24 Episoden angehoben, bei 3 cm nach außen in 5 von 8. Auf allen 20 Testlagen ergibt die Korrektur 6 von 20 angehobenen Würfeln, also 30 %, 95-%-Intervall 12 bis 54 %.
Die Rekonstruktion stimmt im Sim-Bild auf wenige Millimeter; relativ zur Hand liegen die Würfel dennoch 3 cm daneben. Die Ursache des Versatzes ist offen, ein falscher Gelenk-Nullpunkt und eine mitwandernde Kopfkamera scheiden aus. Die Korrektur stimmt nur im Mittel, ist aber Voraussetzung dafür, dass der Closed Loop überhaupt etwas messen kann. Alle späteren Messungen verwenden sie.`,
    },
    {
      id: 'domain-gap',
      kicker: 'Ursache 2 · Domain-Gap',
      time: 70,
      steps: 2,
      html: (k) => `
        <h2>Sim-Bilder sind für das Modell kaum verwertbar</h2>
        <p class="lede">Gleicher Zustand, gleiche Aufgabe, nur das Kamerabild wird ersetzt. Gemessen wird die Abweichung der Handbewegung von der Demonstration.</p>
        <p class="note ${k >= 1 ? 'on' : 'off'} gapnote">Angeglichene Szene (Lauf 70): Fehler −40 %, aber weiterhin 8-mal so groß wie mit Echtbild.</p>
        <figure class="panel right blind">
          <div class="brow real"><img src="${img('real_left_high')}" alt=""><div><b>Echtes Bild</b><i style="--w:6%"></i></div><em>×1</em></div>
          <div class="brow sim"><img src="${img('sim_left_high')}" alt=""><div><b>Sim-Bild</b><i style="--w:80%"></i></div><em>×13</em></div>
          <div class="brow black"><span class="blk"></span><div><b>Schwarzes Bild</b><i style="--w:100%"></i></div><em>kein Bild</em></div>
          <figcaption>Fehler der Handbewegung (MSE), N1.6 · echt 0,0020 und Sim 0,0269: Lauf 66, 8 Episoden · schwarz 0,0338: Lauf 65, 9 Test-Episoden · N1.7: ×36</figcaption>
        </figure>`,
      state: () => ({ sep: S1, cam: cam([2.3, 1.6, 4.4], [2.0, 0.8, 0.4], 38, 0.21) }),
      source: 'Läufe 65, 66 (N1.6 vision-v2 @30 000, N1.7 @44 000), Lauf 70 · Kap. 5.4',
      notes: `(1:10) Die zweite Ursache wiegt schwerer. Wir nehmen exakt denselben Zustand aus dem Datensatz und ersetzen nur das Kamerabild: einmal das reale, einmal das gerenderte aus der Simulation.
Mit dem realen Bild weicht die Handbewegung kaum von der Demonstration ab. Mit dem Sim-Bild ist der Fehler 13-mal so groß, bei N1.7 sogar 36-mal.
Zum Vergleich: Mit einem vollständig schwarzen Bild ist der Fehler nur wenig größer. Die Sim-Bilder liefern dem Modell also fast so wenig verwertbare Information wie gar kein Bild – und ohne visuelle Information kann es den Griff nicht ausrichten.
[Klick] Die Angleichung der Szene an das Echtbild, mit breiterem Tisch und korrigierter Handgelenkkamera, senkt den Fehler um 40 %; er bleibt aber 8-mal so groß. Durch Szenenbau allein ist die Lücke nicht zu schließen. Deshalb setzen wir beim Training an.`,
    },
    // ---------- Gegenmaßnahme ----------
    {
      id: 'cotraining',
      kicker: 'Gegenmaßnahme · Co-Training',
      time: 75,
      steps: 2,
      html: (k) => `
        <h2>Co-Training mit gerenderten Sim-Bildern</h2>
        <p class="lede">187 Trainingsepisoden mit rekonstruierter Würfellage gerendert; jedes siebte Trainingsbeispiel ist ein Sim-Bild.</p>
        <div class="mix">${['cam_left_high', 'cam_right_high', 'real_left_high', 'cam_left_wrist', 'cam_right_high', 'cam_right_wrist'].map((x) => `<img src="${img(x)}" alt="">`).join('')}<img class="s" src="${img('sim70_left_high')}" alt=""></div>
        <div class="deltas ${k >= 1 ? 'on' : 'off'}">
          <div><i>N1.6 · Fehler auf Sim-Bildern</i><b>−53 %</b><span>0,0221 → 0,0104</span></div>
          <div><i>N1.7 · Fehler auf Sim-Bildern</i><b>−82 %</b><span>0,0666 → 0,0123</span></div>
          <p>Nebeneffekt: N1.6 verliert auf Echtbildern leicht (0,0014 → 0,0021), N1.7 nicht.</p>
        </div>`,
      state: () => ({ sep: S2, show: ['cards'], cam: cam([-0.2, 1.75, 3.9], [0.15, 1.1, 0.3], 40, 0.25) }),
      source: 'gate_mse_haende.csv (4-cm-Sim-Bilder, Mittel über 3 Seeds, alle @44 000) · Läufe 72–76, 80, 83, 92',
      notes: `(1:15) Wenn das Modell Sim-Bilder nicht verwerten kann, nehmen wir sie in das Training auf. Dazu spielen wir 187 Trainingsepisoden in der Simulation nach – mit der rekonstruierten Würfellage – und rendern alle vier Kameras. Diese Bilder werden mit den realen gemischt, sodass jedes siebte Trainingsbeispiel aus der Simulation stammt.
Trainiert haben wir vier Modelle auf KISSKI, je 44 000 Schritte: N1.6 und N1.7, jeweils mit 5- und mit 4-cm-Würfeln.
[Klick] Auf zurückgehaltenen Sim-Bildern sinkt der Fehler der Handbewegung bei N1.6 um gut die Hälfte, bei N1.7 um über 80 %.
Als Nebeneffekt wird N1.6 auf Echtbildern etwas schlechter, N1.7 nicht. Ob das am realen Roboter relevant ist, kann nur ein Robotertest zeigen. Entscheidend ist zunächst, wie sich das im Closed Loop auswirkt.`,
    },
    {
      id: 'griffe',
      capture: 5.6, // s Simulationszeit bis zum Standbild (Export)
      kicker: 'Closed Loop · mit Co-Training',
      time: 65,
      steps: 1,
      html: () => `
        <h2>Erste freie Griffe in der Simulation</h2>
        <div class="grip-big"><b class="sim" data-count="2">2</b><span>von 60 Versuchen<br>frei angehoben</span></div>
        <div class="dots">${Array.from({ length: 60 }, (_, i) => `<i class="${i < 2 ? 'hit' : ''}" style="--d:${i * 18}ms"></i>`).join('')}</div>
        <div class="dots-legend"><span><i class="hit"></i>angehoben</span><span><i></i>Würfel berührt, nicht gegriffen</span></div>
        <div class="span-meter"><span>Handöffnung (Anteil der Demo-Spanne)</span>
          <div class="sm-row"><em>vorher</em><i style="--w:25%"></i><b>25 %</b></div>
          <div class="sm-row sim"><em>jetzt</em><i style="--w:73%"></i><b>73 %</b></div>
        </div>
        <p class="tag">Signifikant ist die veränderte Handöffnung; die Griffrate ist gegen 0 von 20 ohne Co-Training statistisch nicht trennbar.</p>`,
      state: () => ({
        sep: S2,
        anim: { sim: 'grasp' },
        restart: true,
        show: ['griff'],
        cam: cam([1.7, 1.45, 3.0], [1.45, 1.1, 0.4], 38, 0.24),
      }),
      source: 'closed_loop.csv · Läufe 88, 96, 97 · Standbild Lauf 88, Ep. 5',
      notes: `(1:05) Das bestplatzierte Modell, N1.6 mit Co-Training auf 4-cm-Würfeln, auf allen 60 Testlagen. Rechts ein Standbild aus der Simulation, Lauf 88, Episode 5: Die linke Hand hält den roten Würfel frei über dem Tisch. Die Animation daneben ist nachgestellt.
Links steht jeder Punkt für einen Versuch: In allen 60 wird der Würfel berührt, in zwei frei angehoben.
Deutlich und signifikant ist die Veränderung der Handöffnung: Sie erreicht jetzt 73 % der Spanne aus den Demonstrationen, vorher 25 %, p = 5 · 10⁻⁶.
Die Griffrate selbst ist dagegen nicht belastbar: 2 von 60 gegen 0 von 20 ist statistisch nicht zu trennen. Wo genau es hängt, zeigen die Bewertungsstufen.`,
    },
    {
      id: 'stufen',
      kicker: 'Closed Loop · Bewertungsstufen',
      time: 50,
      steps: 1,
      html: () => `
        <h2>Erreichen fast immer, Greifen selten, Stapeln nie</h2>
        <div class="funnel">
          <div class="fh"><span></span><em class="g">ohne Co-Training</em><em class="c">mit Co-Training</em></div>
          ${[['erreicht', 'Finger ≤ 4 cm am Würfel', 16, 58], ['berührt', 'Würfel > 1 cm verschoben', 17, 60], ['angehoben', 'frei in der Luft, Hand dran', 0, 2], ['gestapelt', 'fertiger Turm', 0, 0]].map(([n, d, a, b], i) => `
          <div class="fr${i === 2 ? ' hot' : ''}" style="--d:${i * 160}ms"><span><b>${n}</b><small>${d}</small></span>
            <div class="fb g"><i style="--w:${(a / 20) * 100}%"></i><em>${a}/20</em></div>
            <div class="fb c"><i style="--w:${(b / 60) * 100}%"></i><em>${b}/60</em></div></div>`).join('')}
          <p class="fmark">Engpass ist der Griff: Die Hand erreicht den Würfel, schließt aber selten erfolgreich.</p>
        </div>`,
      state: () => ({
        sep: S2,
        anim: { sim: 'miss' },
        restart: true,
        cam: cam([1.9, 1.5, 2.3], [1.05, 1.0, 0.35], 38, 0.3),
      }),
      source: 'closed_loop.csv · Lauf 82 (ohne, 5-cm-Würfel) und Läufe 88+97 (mit, 4-cm-Würfel) · 120 s je Episode',
      notes: `(0:50) Die Stufen von oben nach unten, zunehmend schwerer: erreicht heißt Fingerkuppe höchstens 4 cm vom Würfel, berührt heißt Würfel um mehr als 1 cm verschoben, angehoben heißt frei in der Luft mit der Hand daran, gestapelt ist der fertige Turm.
Grau ohne, Cyan mit Co-Training. Erreichen und Berühren gelingen fast immer, danach bricht die Kette ein: Angehoben wird selten, gestapelt nie. Der Engpass ist also der Griff selbst.
Einschränkend: Die Bedingungen unterscheiden sich in Würfelgröße und Episodenzahl; vergleichbar sind nur die großen Unterschiede. Wie dieses Verhalten konkret aussieht, zeigen zwei aufgezeichnete Episoden.`,
    },
    {
      id: 'videos',
      kicker: 'Closed Loop · Aufzeichnungen',
      time: 60,
      steps: 1,
      layout: 'table',
      html: () => `
        <h2>Zwei co-trainierte Modelle auf derselben Testlage</h2>
        <div class="vids">
          <figure><video data-sync src="assets/video/cl_n16_lauf95_ep1.webm" poster="assets/video/cl_n16_lauf95_ep1.jpg" muted loop playsinline preload="auto"></video>
            <figcaption><b class="real">N1.6 · Co-Training 5 cm</b><span>Checkpoint @40 000 · Lauf 95</span></figcaption></figure>
          <figure><video data-sync src="assets/video/cl_n17_lauf89_ep1.webm" poster="assets/video/cl_n17_lauf89_ep1.jpg" muted loop playsinline preload="auto"></video>
            <figcaption><b class="sim">N1.7 · Co-Training 5 cm (Modell A)</b><span>Checkpoint @44 000 · Lauf 89</span></figcaption></figure>
        </div>
        <p class="bnote vidnote">Testlage 240 (Episode 1), 120 s, vierfach beschleunigt · beide Läufe: 20/20 erreicht, 0/20 frei angehoben</p>`,
      state: () => ({ sep: S2, cam: cam([1.9, 1.5, 2.3], [1.05, 1.0, 0.35], 38, 0.3) }),
      source: 'Simulation/sim_videos (Episode 1) · closed_loop.csv · Chronik Läufe 89, 95',
      notes: `(1:00) Zwei Closed-Loop-Episoden aus Isaac Lab, beide auf derselben Testlage 240 und vierfach beschleunigt. Links N1.6 mit Co-Training auf 5-cm-Würfeln, Zwischenstand nach 40 000 Schritten; rechts N1.7 mit demselben Co-Training, Modell A nach 44 000 Schritten.
Zu sehen ist das Verhalten aus der Stufenauswertung: Beide Modelle fahren gezielt zu den Würfeln und öffnen die Hand weit – deutlich anders als die Ausgangsmodelle. Statt den Würfel zu umschließen, schieben oder kippen sie ihn jedoch. In beiden Läufen erreichen alle 20 Episoden den Würfel, frei angehoben wird keiner.
Co-Training über Renderings ist nicht die einzige Möglichkeit, das Modell an andere Bilder zu gewöhnen. Eine zweite Quelle haben wir vorbereitet, aber noch nicht für ein Training genutzt.`,
    },
    {
      id: 'cosmos',
      kicker: 'Ausblick · Cosmos-Transfer',
      time: 50,
      steps: 3,
      html: (k) => `
        <h2>Cosmos-Transfer: Echtvideos visuell variieren</h2>
        <p class="lede">Ein generatives Modell verändert das Erscheinungsbild echter Videos; Bewegung und aufgezeichnete Aktionen bleiben gültig.</p>
        <div class="cflow">
          <figure class="on"><img src="${img('cosmos_orig')}" alt=""><figcaption>Original</figcaption></figure>
          <span class="arr ${k >= 1 ? 'on' : ''}">→</span>
          <figure class="${k >= 1 ? 'on' : ''}"><canvas data-edges="cosmos_orig" width="320" height="240"></canvas><figcaption>Kantenbild fixiert Roboter, Würfel, Tisch</figcaption></figure>
          <span class="arr ${k >= 2 ? 'on' : ''}">→<small>„warmes Licht, Holztisch“</small></span>
          <figure class="${k >= 2 ? 'on' : ''} var"><img src="${img('cosmos_var')}" alt=""><figcaption>Cosmos-Variante</figcaption></figure>
        </div>
        <p class="tag">Pipeline einmal vollständig ausgeführt (2 Episoden × 3 Varianten) · Training damit steht aus</p>`,
      state: (k) => ({
        tableWood: k >= 2,
        warm: k >= 2,
        anim: { real: 'stack' },
        cam: cam([0.6, 1.6, 2.6], [0, 1.05, 0.3], 38, 0.27),
      }),
      source: 'latex/figures/cosmos/ep000_f450_*.png · Kap. 6 · Teilprojekt Maximilian Berger',
      notes: `(0:50) Teilprojekt von Maximilian Berger (optional Sprecherwechsel). Statt Sim-Bilder zu rendern, verändert NVIDIA Cosmos-Transfer das Erscheinungsbild der realen Videos.
[Klick] Aus jedem Bild wird ein Kantenbild berechnet. Es fixiert Roboter, Würfel und Tisch an ihrer Position.
[Klick] Ein Text-Prompt beschreibt den neuen Stil, hier warmes Licht und ein Holztisch. Da die Bewegung identisch bleibt, gelten die aufgezeichneten Aktionen unverändert – das ist Domain Randomization auf realen Daten.
Stand: Die Pipeline ist einmal vollständig gelaufen, 2 Quell-Episoden mit je 3 Varianten bei rund 65 GB Grafikspeicher. Ein Training damit steht aus. Damit zu den Grenzen der bisherigen Ergebnisse.`,
    },
    // ---------- Rückblick ----------
    {
      id: 'grenzen',
      kicker: 'Grenzen und nächste Schritte',
      time: 60,
      steps: 1,
      html: () => `
        <h2>Kein Stapel, kein Test am realen Roboter</h2>
        <p class="lede">Gestapelt: 0. Alle Aussagen zur Aufgabe stammen aus der Simulation. Griffraten aus 20–60 Episoden sind statistisch kaum unterscheidbar.</p>
        <ol class="next">
          <li><b>Robotertest</b> Co-Training-Modell gegen vision-v2 am realen G1</li>
          <li><b>Griffrate erhöhen</b> mehr Render-Episoden oder Reinforcement Learning</li>
          <li><b>Metriken schärfen</b> Gate-Schwelle, Kontaktkriterium</li>
        </ol>`,
      state: () => ({ sep: S2, labels: true, anim: { sim: 'miss' }, restart: true, cam: cam([0.2, 2.2, 5.4], [0, 0.85, 0.3], 38, 0.2) }),
      source: 'next-steps.md §2 (Punkte 3, 4, 5, 7) · Kap. 7',
      notes: `(1:00) Die Grenzen: Kein Würfel wurde gestapelt, und alle Aussagen zur Aufgabe stammen aus der Simulation. Bei null Treffern in 20 Episoden reicht das 95-%-Intervall bis 17 %; kleine Griffraten sind damit nicht unterscheidbar.
Hinzu kommen Schwächen der Metriken: „angehoben“ zählt auch einen Würfel, der auf einem anderen aufliegt, deshalb bestätigen wir Treffer im Video. Und die Gate-Schwelle lassen auch ältere Modelle passieren.
Die nächsten Schritte in dieser Reihenfolge: erstens der Robotertest; er entscheidet, ob der Echtbild-Verlust von N1.6 tragbar ist. Zweitens die Griffrate erhöhen – nach unserer vorab festgelegten Regel mit mehr Render-Episoden, alternativ mit Reinforcement Learning, für das jetzt erstmals ein Startsignal vorliegt. Drittens Gate und Erfolgskriterium nachschärfen.
Abschließend ein Rückblick auf den Projektverlauf.`,
    },
    {
      id: 'verlauf',
      kicker: 'Rückblick · Verlauf',
      time: 45,
      steps: 1,
      layout: 'timeline',
      html: () => `
        <h2>Erst die Rechenressourcen, dann der Fortschritt</h2>
        <div class="panel tl">
          <div class="tl-months">${['April', 'Mai', 'Juni', 'Juli', 'August', 'September', 'Oktober'].map((m) => `<span>${m}</span>`).join('')}</div>
          <div class="tl-lane"><i>Rechnen</i>
            <b class="rent" style="--a:0;--b:4">Mietkarten · vast.ai, trooper.ai · ~100 € privat</b>
            <b class="kis" style="--a:1;--b:7">KISSKI · 4× A100 · Training</b>
            <b class="ikr" style="--a:3;--b:7">IKR-Server · 2× RTX PRO 6000 · Simulation</b>
          </div>
          <div class="tl-events">
            <p style="--m:0">Start in drei Paketen · eigene Rechner unzureichend</p>
            <p style="--m:1">KISSKI verfügbar · Container-Pipeline · Lauf 1</p>
            <p style="--m:2">Lauf 2 · erste Sim-Bewertung 0/20</p>
            <p style="--m:3">RoboCasa-Test der Inferenz</p>
            <p style="--m:4">Isaac Sim 6.0 · Lauf 3 · N1.7-Pfad · Geometrie korrigiert</p>
            <p style="--m:5">Image je GR00T-Generation · Cosmos-Pipeline</p>
            <p class="hot" style="--m:6">Lauf 4 · beide Ursachen gemessen · Co-Training</p>
          </div>
        </div>`,
      state: () => ({ sep: S2, cam: cam([0.0, 1.25, 4.4], [0, 0.42, 0.3], 38, 0) }),
      source: 'Kap. 2 (Rechenumgebungen), Kap. 8 (Verlauf, Ressourcen, Projektkarte) · docs/historie.md',
      notes: `(0:45) Das Projekt lief von April bis November, die Messungen bis Oktober.
Oben die Rechenressourcen: Mietkarten bis Juli, KISSKI für das Training ab Mai, der IKR-Server für die Simulation ab Juli. Die inhaltlichen Meilensteine darunter folgen dieser Verfügbarkeit: erste Simulationsbewertung im Juni, Umstieg auf Isaac Sim 6.0 und Korrektur der Robotergeometrie im August.
Die entscheidenden Diagnoseschritte fielen in den Oktober: beide Ursachen gemessen, anschließend Co-Training. Ein Teil der Zeit davor ging in Fehler, die sich nicht durch eine Fehlermeldung bemerkbar gemacht haben.`,
    },
    {
      id: 'fehler',
      capture: 3.0,
      kicker: 'Rückblick · Stille Fehler',
      time: 60,
      steps: 1,
      html: () => `
        <h2>Die teuersten Fehler blieben unbemerkt</h2>
        <div class="cards4">
          <div><b>Train/Test-Split inaktiv</b><span>Im ersten Lauf ohne zurückgehaltene Testepisoden: Die Validierungseinstellung im GR00T-Code wird nicht ausgewertet.</span></div>
          <div><b>Sim-Kameras um 95–137° verdreht</b><span>Die Prüfung verwendete dieselbe fehlerhafte Umrechnung wie die Kamera selbst.</span></div>
          <div class="sim"><b>Hand schloss nie vollständig</b><span>Vier Fingergelenke mit falschem Vorzeichen, die Sim begrenzte die Sollwerte ohne Meldung. Becken 0,85 statt 0,764 m. Behoben am 24.08.</span></div>
          <div class="sim"><b>Würfel 3 cm zu weit innen</b><span>Erst sichtbar, als das Demo-Replay als Referenz gemessen wurde (Lauf 62).</span></div>
        </div>`,
      state: () => ({
        sep: S2,
        anim: { sim: 'clamp' },
        restart: true,
        cam: cam([2.3, 1.55, 2.2], [1.2, 1.0, 0.35], 38, 0.26),
      }),
      source: 'Kap. 8.2 der Ausarbeitung · Läufe 34, 62 · Cosmos: Kap. 6.3',
      notes: `(1:00) Die meiste Zeit haben nicht Abstürze gekostet, sondern Fehler, die plausible, aber falsche Ergebnisse lieferten.
Der Train/Test-Split war im ersten Lauf nicht aktiv, weil die entsprechende Einstellung im GR00T-Code nicht ausgewertet wird. Die Sim-Kameras waren um 95 bis 137 Grad verdreht; unsere Prüfung hat das nicht erkannt, weil sie dieselbe fehlerhafte Umrechnung verwendete.
Am folgenreichsten war eine Vorzeichenumkehr an vier Fingergelenken: Die Simulation hat die Sollwerte ohne Meldung begrenzt, die Hand konnte bis zum 24. August nie vollständig schließen. Greifergebnisse vor diesem Datum sind nur untereinander vergleichbar.
Der 3-cm-Versatz fiel erst auf, als wir eine Referenz gemessen haben. Bei Cosmos ähnlich: OpenCV las die AV1-Videos nicht und lieferte ohne Meldung null Frames.
Die Konsequenz: Prüfungen müssen das tatsächliche Verhalten testen, unabhängig vom geprüften Code. Daraus und aus dem übrigen Verlauf leiten sich unsere Lessons Learned ab.`,
    },
    {
      id: 'lessons',
      kicker: 'Lessons Learned',
      time: 75,
      steps: 1,
      html: () => `
        <h2>Was wir beim nächsten Projekt anders machen</h2>
        <div class="lesson-main"><b>Zielumgebung früh festlegen und die Trainingsdaten dort erzeugen.</b><span>Beide gemessenen Ursachen folgen aus dem Wechsel von realen Trainingsdaten zur Bewertung in der Simulation (Real-to-Sim).</span></div>
        <ol class="lessons">
          <li><b>Referenz zuerst</b> Erst muss das Demo-Replay die Aufgabe lösen, dann wird die Policy gemessen. Würfelpositionen dafür direkt im Datensatz mit aufzeichnen, statt sie zu rekonstruieren.</li>
          <li><b>Wirkung messen, nicht Ähnlichkeit</b> Ein SigLIP-Abstand von 0,22 (echt–echt 0,27) sagte nichts über die Wirkung auf die Policy aus.</li>
          <li><b>Entscheidungsregeln vorab quantifizieren</b> Episodenzahl, Seeds und Erfolgskriterium vor dem Lauf als Zahl festlegen.</li>
          <li><b>Hardware und Zugänge zuerst klären</b> Je Teilaufgabe: Grafikspeicher, RT-Kerne, dauerhafter Zugang.</li>
        </ol>`,
      state: () => ({ sep: S3, seam: true, anim: { real: 'probe', sim: 'grasp' }, orbit: { c: [0, 0.95, 0.3], r: 4.2, h: 2.0, speed: 0.05, phase: 0.25, shift: 0.3 } }),
      source: 'Kap. 8.5 der Ausarbeitung (Lessons Learned) · Läufe 22, 57, 62, 65, 66, 80',
      notes: `(1:15) Würden wir das Projekt erneut beginnen, würden wir fünf Dinge anders angehen.
Erstens: die Zielumgebung zu Beginn festlegen und die Trainingsdaten genau dort erzeugen. Wir haben auf realen Daten trainiert und in der Simulation bewertet; beide Ursachen folgen aus diesem Wechsel. Co-Training ist demgegenüber nur eine nachträgliche Korrektur.
Zweitens: Referenz zuerst. Bis Lauf 56 haben wir Policies gegen eine Referenz gemessen, die selbst praktisch nichts anhob. Bei eigener Datenaufnahme würden wir zudem die Würfelpositionen direkt im Datensatz aufzeichnen; die Rekonstruktion aus dem Kamerabild entfiele dann.
Drittens: Wirkung messen, nicht Ähnlichkeit. Der SigLIP-Abstand stufte die Sim-Bilder als ähnlich genug ein, die Policy verlor auf ihnen trotzdem fast so viel wie mit schwarzen Bildern.
Viertens: Entscheidungsregeln vorab quantifizieren; „deutlich besser“ war in unserem Gate nicht als Zahl festgelegt.
Fünftens: Hardware und Zugänge zuerst klären – je Teilaufgabe Grafikspeicher, RT-Kerne und festen Zugang.`,
    },
    {
      id: 'fazit',
      kicker: 'Fazit',
      time: 70,
      steps: 2,
      layout: 'center',
      html: (k) => k === 0 ? `
        <div class="goals">
          <div class="ok"><i>✓</i><b>Reproduzierbares Fine-Tuning</b><span>lokal und auf KISSKI; N1.6 und N1.7 auf Echtbildern gleichauf</span></div>
          <div class="ok"><i>✓</i><b>Bewertung ohne Roboter</b><span>Sim2Real-Gap quantifiziert: Würfellage (3 cm) und visueller Domain-Gap (×13)</span></div>
          <div class="ok"><i>✓</i><b>Dokumentierte Übergabe</b><span>Schnittstellen, Anleitungen, Laborbuch mit Läufen 1–97</span></div>
          <div class="open"><i>○</i><b>Offen</b><span>Sim2Real-Gap nicht geschlossen: kein Stapel, kein Robotertest</span></div>
        </div>` : `
        <h2 class="big">Das Fine-Tuning gelingt. Begrenzt wird das Ergebnis durch den Sim2Real-Gap – er ist gemessen und durch <span class="nw">Co-Training</span> verkleinert, aber nicht geschlossen.</h2>`,
      state: () => ({ sep: 0, anim: { real: 'stack' }, orbit: { c: [0, 0.55, 0.35], r: 3.6, h: 2.3, speed: 0.06, phase: 0.0, shift: 0 } }),
      source: 'Kap. 9 der Ausarbeitung (Fazit) · Animation zeigt das Ziel, keine Messung',
      notes: `(1:10) Zurück zu den drei Zielen. Erstens: Das Fine-Tuning läuft reproduzierbar, lokal und auf KISSKI; auf Echtbildern folgen N1.6 und N1.7 den Demonstrationen gleich gut.
Zweitens: Die Bewertung ohne Roboter steht, und sie erklärt das Scheitern über den Sim2Real-Gap. Üblicherweise meint der Begriff den Transfer von der Simulation auf den realen Roboter; wir haben dieselbe Lücke in umgekehrter Richtung erlebt – trainiert auf realen Daten, bewertet in der Simulation. Sie zerfällt in zwei gemessene Anteile: einen geometrischen, die Würfellage relativ zur Hand mit rund 3 cm Versatz, und einen visuellen, den 13-fachen Fehler auf Sim-Bildern.
Drittens: Schnittstellen, Anleitungen und das Laborbuch liegen im Repository.
Offen bleibt, die Lücke zu schließen: Co-Training verkleinert den visuellen Anteil deutlich und liefert erste Griffe, aber keinen Stapel, und ob das Modell am realen Roboter greift, ist ungeprüft.
[Klick] Zusammengefasst: Das Fine-Tuning gelingt. Begrenzt wird das Ergebnis durch den Sim2Real-Gap – er ist gemessen und verkleinert, aber nicht geschlossen. Der nächste Schritt ist deshalb der Test am realen Roboter.`,
    },
    {
      id: 'credits',
      kicker: 'Quellen und Lizenzen',
      time: 20,
      steps: 1,
      layout: 'credits',
      html: () => `
        <h2>Quellen, Lizenzen, KI-Nutzung</h2>
        <div class="credits">
          <div><h3>Modelle</h3><p>NVIDIA Isaac GR00T N1.6 und N1.7 (Fork lucam06/Isaac-GR00T) · NVIDIA Cosmos-Transfer2.5 · Lizenzen laut Modellkarten</p></div>
          <div><h3>Daten</h3><p>unitreerobotics/G1_Dex3_BlockStacking_Dataset (Apache-2.0) · eigene Renderdaten luca-mue/g1-dex3-rendered-v3-*</p></div>
          <div><h3>Simulation und Rechnen</h3><p>NVIDIA Isaac Lab / Isaac Sim · KISSKI-Cluster der GWDG · IKR-Server · vast.ai</p></div>
          <div><h3>Diese Präsentation</h3><p>Robotermodell: unitreerobotics/unitree_ros (BSD-3-Clause) · three.js (MIT) · Schrift Inter (SIL OFL 1.1)</p></div>
          <div><h3>KI-Nutzung</h3><p>Code, Auswertungen, Dokumentation und diese Präsentation entstanden mit Unterstützung von Claude (Claude Code, Anthropic). Jede Zahl ist mit Quelle belegt: presentation/zahlen.md</p></div>
          <div><h3>Repository</h3><p>github.com/Docboter/projektarbeit_humanoider_roboter</p></div>
        </div>`,
      state: () => ({ sep: 0, anim: { real: 'stack' }, orbit: { c: [0, 0.95, 0.35], r: 3.4, h: 2.0, speed: 0.05, phase: 1.2, shift: 0.22 } }),
      source: '',
      notes: `(0:20) Quellen und Lizenzen. Code, Auswertungen, Dokumentation und diese Präsentation sind mit Unterstützung von Claude entstanden; jede Zahl ist mit Laufnummer im Repository belegt.`,
    },
    {
      id: 'danke',
      kicker: 'Abschluss',
      layout: 'title',
      time: 15,
      steps: 1,
      html: () => `
        <img class="logo" src="${img('logo')}" alt="Logo Hochschule Kempten">
        <h1 class="title">Vielen Dank für<br>Ihre Aufmerksamkeit</h1>
        <p class="subtitle">Wir freuen uns auf Ihre Fragen.</p>
        <p class="authors">${META.authors}</p>
        <p class="meta">${META.advisor} · github.com/Docboter/projektarbeit_humanoider_roboter</p>`,
      state: () => ({
        sep: S2, seam: true,
        anim: { real: 'stack', sim: 'stack' },
        restart: true,
        orbit: { c: [0, 0.95, 0.35], r: 4.0, h: 2.0, speed: 0.05, phase: 0.3, shift: 0.16 },
      }),
      source: '',
      notes: `(0:15) Vielen Dank für Ihre Aufmerksamkeit, und Ihnen, Herr Lorenzen, für die Betreuung. Wir freuen uns auf Ihre Fragen; für Details haben wir Backup-Folien vorbereitet (Taste O öffnet die Übersicht).`,
    },
    // ---------- Backup für die Fragerunde (nicht im Zeitplan, Seitenzahl „B1“ …) ----------
    {
      id: 'b-regelkreis',
      backup: true,
      kicker: 'Backup · Regelkreis',
      time: 0,
      steps: 1,
      layout: 'backup',
      html: () => `
        <h2>Policy-Server und Regelkreis</h2>
        <table class="btable">
          <tr><th>Protokoll</th><td>ZeroMQ REQ/REP, Port 5555, msgpack · Endpunkt <code>get_action</code> (dazu ping, reset, get_modality_config, kill)</td></tr>
          <tr><th>Anfrage</th><td>4 Kamerabilder 480 × 640 RGB · 4 × 7 Gelenkwinkel (rad) · Aufgabentext „stack three block“</td></tr>
          <tr><th>Antwort</th><td>16 × 28 absolute Gelenkziele; Arme sagt das Modell relativ zum Zustand voraus, der Server rechnet sie um</td></tr>
          <tr><th>Takt</th><td>Sim führt 8 der 16 Ziele mit 30 Hz aus (267 ms), dann neue Anfrage</td></tr>
          <tr><th>Latenz</th><td>N1.6 auf RTX PRO 6000, 4 Denoising-Schritte: 74 ms im Server, ~88 ms über ZMQ; bis 188 ms bei geteilter GPU</td></tr>
          <tr><th>Robustheit</th><td>Client wartet höchstens 20 s, danach Neuverbindung · ein Roboter ließe sich mit demselben Protokoll anbinden</td></tr>
        </table>`,
      state: () => ({ sep: S3, orbit: { c: [0, 0.9, 0.2], r: 5.2, h: 2.6, speed: 0.03, phase: 1.2, shift: 0 } }),
      source: 'Kap. 3.3 der Ausarbeitung · docs/schnittstellen.md · docs/simulation/inferenz-optimierung.md',
      notes: `Backup: Details zum Policy-Server, falls nach Latenz, Protokoll oder Roboteranbindung gefragt wird.`,
    },
    {
      id: 'b-stufen',
      backup: true,
      kicker: 'Backup · Bewertungsstufen',
      time: 0,
      steps: 1,
      layout: 'backup',
      html: () => `
        <h2>Bewertungsstufen im Closed Loop</h2>
        <table class="btable">
          <tr><th>reached</th><td>Fingerkuppe ≤ 4 cm von der Würfelmitte</td></tr>
          <tr><th>grasp_attempted</th><td>Fingerspanne des Kommandos ≥ 30 % der Demo-Spanne (2,094 rad)</td></tr>
          <tr><th>touched</th><td>Würfel um > 1 cm verschoben</td></tr>
          <tr><th>lifted</th><td>Würfelschwerpunkt > 2 cm angehoben (zählt auch Kippen: +1,04 cm Kante, +1,83 cm Ecke)</td></tr>
          <tr><th>lifted_clear</th><td>Würfelunterseite > 2 cm über dem Tisch und im selben Schritt eine Fingerkuppe ≤ 4 cm entfernt (seit 13.10.)</td></tr>
          <tr><th>stacked</th><td>drei Würfel < 3 cm seitlich versetzt, Höhe > 2 Kanten − 2 cm, alle < 0,05 m/s</td></tr>
        </table>
        <p class="bnote">Abgebrochene Episoden zählen nicht · Treffer im Video bestätigt</p>`,
      state: () => ({ sep: S3, orbit: { c: [0, 0.9, 0.2], r: 5.2, h: 2.6, speed: 0.03, phase: 1.6, shift: 0 } }),
      source: 'Kap. 3.4 und 7.3 der Ausarbeitung · Simulation/g1_dex3_sim',
      notes: `Backup: Definition der Stufen und ihrer bekannten Schwächen (lifted zählt Kippen, daher lifted_clear).`,
    },
    {
      id: 'b-gate',
      backup: true,
      kicker: 'Backup · Vorregistriertes Gate',
      time: 0,
      steps: 1,
      layout: 'backup',
      html: () => `
        <h2>Modell C öffnet die Hand fast dreimal so weit</h2>
        <figure class="panel bfig">${PresCharts.spanne()}
          <figcaption>Max. Fingerspanne je Episode, Median und Spannweite · 10 Episoden à 40 s · Lauf 96 · exakter Rangtest, einseitig</figcaption></figure>
        <ul class="bside">
          <li><b>p = 0,001</b> gegen die vorregistrierte Referenz (Lauf 34, alte Szene)</li>
          <li><b>p = 5 · 10⁻⁶</b> gegen dasselbe Rezept ohne Renderdaten (vision-v2)</li>
          <li><b>p = 0,07</b> gegen das älteste Modell (Lauf 1) – nur Tendenz</li>
          <li class="dim">Belastbar ist das veränderte Verhalten, nicht die Griffrate.</li>
        </ul>`,
      state: () => ({ sep: S3, orbit: { c: [0, 0.9, 0.2], r: 5.2, h: 2.6, speed: 0.03, phase: 2.0, shift: 0 } }),
      source: 'closed_loop.csv (Lauf 96) · Kap. 5.5.4 der Ausarbeitung · docs/training/co-training.md §5',
      notes: `Backup: Die vorab festgelegte Regel war „Hand öffnet deutlich weiter als vorher“. Schwächen: „deutlich“ nicht als Zahl, Referenz aus der alten Szene; deshalb zusätzlich Vergleiche in der heutigen Szene.`,
    },
    {
      id: 'b-modelle',
      backup: true,
      kicker: 'Backup · Modelle',
      time: 0,
      steps: 1,
      layout: 'backup',
      html: () => `
        <h2>Modelle und Checkpoints</h2>
        <table class="btable models">
          <tr><th>Modell</th><th>Lauf</th><th>Gen.</th><th>Trainingsdaten</th><th>Hugging Face luca-mue/groot-g1dex3-…</th></tr>
          <tr><td>N1.6 vision-v2</td><td>3</td><td>N1.6</td><td>Unitree, Episoden 0–239</td><td>vision-v2-44000</td></tr>
          <tr><td>N1.7 vision-v1</td><td>4</td><td>N1.7</td><td>Unitree, Episoden 0–239</td><td>n17-vision-v1-ckpt44000</td></tr>
          <tr><td>Modell A</td><td>75</td><td>N1.7</td><td>+ Render 5 cm</td><td>cotrain-v3-cube5-n17-ckpt44000</td></tr>
          <tr><td>Modell B</td><td>73</td><td>N1.6</td><td>+ Render 5 cm</td><td>cotrain-v3-cube5-ckpt44000</td></tr>
          <tr class="hi"><td>Modell C</td><td>74</td><td>N1.6</td><td>+ Render 4 cm · bestes in der Sim</td><td>cotrain-v3-cube4-ckpt44000</td></tr>
          <tr><td>Modell D</td><td>76</td><td>N1.7</td><td>+ Render 4 cm</td><td>cotrain-v3-cube4-n17-ckpt44000</td></tr>
        </table>
        <p class="bnote">Alle 44 000 Schritte · Render-Datensätze v3: 187 Episoden, 29 890 Frames je Würfelgröße, Mischung 0,15 · N1.7 mit NVIDIA-Rezept (State-Dropout 0,2)</p>`,
      state: () => ({ sep: S3, orbit: { c: [0, 0.9, 0.2], r: 5.2, h: 2.6, speed: 0.03, phase: 2.4, shift: 0 } }),
      source: 'Kap. 2.5 und 3.2 der Ausarbeitung (Modelle, Checkpoint-Schnittstelle)',
      notes: `Backup: Welches Modell ist welches – für Fragen nach A–D und den Hugging-Face-Repositorys.`,
    },
    {
      id: 'b-rechnen',
      backup: true,
      kicker: 'Backup · Rechenumgebungen',
      time: 0,
      steps: 1,
      layout: 'backup',
      html: () => `
        <h2>Rechenumgebungen</h2>${rechenTabelle()}`,
      state: () => ({ sep: S3, orbit: { c: [0, 0.9, 0.2], r: 5.2, h: 2.6, speed: 0.03, phase: 2.8, shift: 0 } }),
      source: 'Kap. 2.3 der Ausarbeitung (Rechenumgebungen)',
      notes: `Backup: Hardware und warum Training und Simulation auf verschiedenen Maschinen laufen (identisch mit Station 6).`,
    },
    {
      id: 'b-team',
      backup: true,
      kicker: 'Backup · Arbeitsteilung',
      time: 0,
      steps: 1,
      layout: 'backup',
      html: () => `
        <h2>Wer hat was gemacht</h2>
        <table class="btable">
          <tr><th>Infrastruktur</th><td>Container-Trainingspipeline, KISSKI-Anbindung, Bedienoberfläche run.sh <em>Luca Mücke</em></td></tr>
          <tr><th>Training und Daten</th><td>Roboterkonfiguration, Konvertierung, Split, Checkpoint-Wahl <em>Luca Mücke</em> · Migration auf N1.7 <em>Matthias Späth</em> · Cosmos-Augmentierung <em>Maximilian Berger</em></td></tr>
          <tr><th>Simulation</th><td>Isaac-Lab-Szene, Kalibrierung, Diagnose, Co-Training, RL-Pipeline <em>Luca Mücke</em> · Replay-Videos, Würfellage <em>gemeinsam</em> · Inferenz-Optimierung <em>Matthias Späth</em></td></tr>
          <tr><th>Dokumentation</th><td>Repository-Wiki, Ausarbeitung <em>gemeinsam</em></td></tr>
        </table>
        <p class="bnote">Geplant waren drei Pakete mit je einer Person (Infrastruktur, Training, Simulation); im Verlauf verschoben sich die Schwerpunkte.</p>`,
      state: () => ({ sep: S3, orbit: { c: [0, 0.9, 0.2], r: 5.2, h: 2.6, speed: 0.03, phase: 3.2, shift: 0 } }),
      source: 'Kap. 1.4 der Ausarbeitung (Aufteilung der Arbeit)',
      notes: `Backup: Arbeitsteilung laut Ausarbeitung, Tabelle 1.2.`,
    },
  ];

  // Vorher/Nachher-Regler (Station 'sim')
  function compare(k) {
    const right = k >= 2 ? 'sim70_left_high' : 'sim_left_high';
    const lab = k >= 2 ? 'Sim, angeglichen (Lauf 70)' : 'Sim, erste Szene';
    return `<figure class="panel right compare interactive" data-compare>
      <div class="cmp">
        <img class="cmp-a" src="${img('real_left_high')}" alt="Echtes Kamerabild">
        <div class="cmp-b"><img src="${img(right)}" alt="Simuliertes Kamerabild"></div>
        <div class="cmp-h"><span></span></div>
        <span class="cmp-l real">Echt</span><span class="cmp-l sim">${lab}</span>
      </div>
      <figcaption>Kopfkamera links · Regler ziehen</figcaption></figure>`;
  }

  // Der Pfad ist nur in 'pipeline' voll und in 'training' gedimmt zu sehen
  stations.forEach((s) => {
    const st = s.state;
    s.state = (k) => Object.assign({ loop: -1 }, st(k));
  });

  window.PresStations = { META, stations };
})();
