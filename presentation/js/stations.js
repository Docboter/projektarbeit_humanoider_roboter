// TL;DR: Inhalt der Präsentation: 20 Stationen + 6 Backup-Folien mit Folientext (≤ ~25 Wörter), Sprechernotizen,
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

  const stations = [
    {
      id: 'titel',
      kicker: 'Projektarbeit',
      layout: 'title',
      time: 45,
      steps: 1,
      html: () => `
        <img class="logo" src="${img('logo')}" alt="Logo Hochschule Kempten">
        <h1 class="title">${META.title}</h1>
        <p class="subtitle">${META.sub}</p>
        <p class="authors">${META.authors}</p>
        <p class="meta">${META.advisor}${META.date ? ' · ' + META.date : ''}</p>`,
      state: () => ({ orbit: { c: [0, 0.95, 0.35], r: 3.3, h: 1.85, speed: 0.07, phase: 0.6, shift: 0.16 } }),
      source: '',
      notes: `(0:45) Begrüßung, wer wir sind. Thema: ein vortrainiertes Robotermodell, NVIDIA GR00T, auf einen humanoiden Roboter anpassen, den Unitree G1 mit DEX3-Händen.
Roter Faden heute: die Reise eines einzigen Griffs – vom Datensatz über das Training bis in die Simulation.
Vorweg ehrlich: Am Ende steht kein Turm. Aber wir können zeigen, warum nicht, und was der erste Schritt dahin war.`,
    },
    {
      id: 'aufgabe',
      capture: 4.4, // s Simulationszeit bis zum Standbild (Export)
      kicker: 'Die Aufgabe',
      time: 60,
      steps: 1,
      html: () => `
        <h2>Ein Modell, das sieht, liest und handelt</h2>
        <p class="lede">Kamerabilder und ein Satz Sprache hinein, Arm- und Handbefehle heraus. Ziel: Der G1 stapelt drei Würfel, ohne programmierte Bewegung.</p>
        <p class="tag">Animation des Ziels, keine Messung</p>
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
      notes: `(1:00) VLA heißt Vision-Language-Action: Das Modell bekommt Kamerabilder und eine Aufgabenbeschreibung und gibt direkt Gelenkbefehle aus.
GR00T ist von NVIDIA auf vielen Robotern vortrainiert; wir passen es mit wenigen hundert Demonstrationen an Roboter und Aufgabe an.
Wichtig: Was Sie hier sehen, ist eine Animation des Ziels, keine Messung.
Ein echter G1 stand uns nicht zur Verfügung. Bewertet wird deshalb auf aufgezeichneten Episoden und in einer Simulation – diese Lücke zwischen Training und Bewertung zieht sich durch das ganze Projekt.
Unten die drei Ziele der Arbeit: reproduzierbares Fine-Tuning, eine Bewertung ohne Roboter, die erklärt, ob und warum das Modell die Aufgabe löst, und eine dokumentierte Übergabe. Am Ende kommen wir auf genau diese drei zurück.`,
    },
    {
      id: 'fahrplan',
      kicker: 'Fahrplan',
      time: 30,
      steps: 1,
      html: () => `
        <h2>Ein halbes Jahr in fünf Teilen</h2>
        <ol class="agenda">
          <li><b>Wie wir gearbeitet haben</b><span>Plan, Hardware, Team</span></li>
          <li class="real"><b>Training</b><span>Daten, Pipeline, Ergebnis auf echten Bildern</span></li>
          <li class="sim"><b>Simulation</b><span>kein Griff – zwei Ursachen gefunden</span></li>
          <li class="sim"><b>Gegenmaßnahme</b><span>Co-Training, erste Griffe</span></li>
          <li><b>Rückblick</b><span>Grenzen, Lessons Learned, Fazit</span></li>
        </ol>`,
      state: () => ({ cam: cam([0.15, 1.4, 2.75], [0, 1.3, 0.25], 38, 0.2) }),
      source: 'Aufbau wie Kap. 1.3 der Ausarbeitung',
      notes: `(0:30) Kurz der Fahrplan: Zuerst, wie wir gearbeitet haben – mit welchem Plan wir gestartet sind, woran es bei der Hardware hing und wie wir als Team zusammengefunden haben.
Dann das Training, danach der Test in der Simulation mit den zwei Ursachen, warum dort nichts gegriffen wird, und unsere Gegenmaßnahme. Am Ende Rückblick und Fazit.`,
    },
    {
      id: 'ausgangslage',
      kicker: 'Ausgangslage · April',
      time: 45,
      steps: 1,
      html: () => `
        <h2>Der Plan: drei Pakete, drei Personen</h2>
        <p class="lede">Jeder baut seinen Teil allein und parallel auf. Erfahrung mit Docker, Isaac Sim und großen Modellen hatten wir kaum.</p>
        <div class="team3">
          <div><b>Infrastruktur</b><span>Container, Zugang zu Rechnern, Ablage</span><em>Maximilian Berger</em></div>
          <div class="real"><b>Training</b><span>Datensatz, Fine-Tuning, Checkpoints</span><em>Luca Mücke</em></div>
          <div class="sim"><b>Simulation</b><span>Szene in Isaac Lab, Test im Regelkreis</span><em>Matthias Späth</em></div>
        </div>`,
      state: () => ({ cam: cam([0.15, 1.4, 2.75], [0, 1.3, 0.25], 38, 0.2) }),
      source: 'Kap. 1.4 der Ausarbeitung (geplante Arbeitspakete) · Kap. 8.1',
      notes: `(0:45) So haben wir im April angefangen: drei Arbeitspakete, jedes mit einer verantwortlichen Person.
Maximilian sollte die Infrastruktur aufbauen, also Container und den Zugang zu Rechnern, Luca das Training und Matthias die Simulation in Isaac Lab.
Alle drei Stränge liefen parallel los. Mit Docker, Isaac Sim und dem Fine-Tuning großer Modelle hatte von uns kaum jemand Erfahrung – die mussten wir erst sammeln.`,
    },
    {
      id: 'hardware',
      kicker: 'Die ersten Monate · Hardware',
      time: 70,
      steps: 1,
      html: () => `
        <h2>Zuerst fehlte die passende Hardware</h2>
        <div class="cards4 hw">
          <div class="grey"><i>April</i><b>Eigene Rechner</b><span>8 bzw. 12 GB Grafikspeicher – GR00T braucht mindestens 24 GB. Die Simulation lief unter Windows gar nicht.</span></div>
          <div class="grey"><i>April – Juli</i><b>Gemietete GPUs</b><span>Erste Versuche auf vast.ai und trooper.ai, rund 100 € privat bezahlt.</span></div>
          <div><i>ab Mai</i><b>KISSKI-Cluster</b><span>Trainiert zuverlässig, kann aber nicht rendern: Den Karten fehlen RT-Kerne.</span></div>
          <div class="sim"><i>ab Juli</i><b>IKR-Server</b><span>Endlich Simulation – aber geteilt und oft belegt. Die neuen Karten erzwangen Isaac Sim 6.0.</span></div>
        </div>
        <p class="note on hw-note">Zwei Monate ohne sichtbaren Fortschritt.</p>`,
      state: () => ({ cam: cam([-2.2, 1.9, 3.3], [-0.9, 1.0, 0.3], 38, 0.0) }),
      source: 'Kap. 2.3 (Rechenumgebungen), Kap. 8.1 und 8.3 (Verlauf, Ressourcen) der Ausarbeitung',
      notes: `(1:10) Bevor wir überhaupt über Robotik reden konnten, hatten wir ein Hardware-Problem.
Unsere eigenen Rechner haben 8 bzw. 12 GB Grafikspeicher. GR00T braucht schon bei kleinster Batchgröße 24 GB, und Isaac Sim lief unter Windows nicht. Ab Mai haben wir deshalb alles unter Linux in Docker-Containern gemacht.
Für erste Versuche haben wir GPUs gemietet, bei vast.ai und trooper.ai – rund 100 Euro aus eigener Tasche.
Ab Mai hatten wir den KISSKI-Cluster der GWDG. Der trainiert zuverlässig, kann aber nicht rendern, weil A100 und H100 keine RT-Kerne haben. Die Simulation lief deshalb erst ab Juli auf dem IKR-Server – geteilt mit anderen, oft belegt, und seine neuen Blackwell-Karten haben im August den Umstieg auf Isaac Sim 6.0 erzwungen.
Ergebnis: Die ersten zwei Monate brachten kaum sichtbaren Fortschritt.`,
    },
    {
      id: 'zusammen',
      kicker: 'Wendepunkt · Ende Mai / Juni',
      time: 75,
      steps: 2,
      html: (k) => `
        <h2>Aus drei Paketen wird ein Team</h2>
        <p class="lede">Die Themen hingen zu eng zusammen, um sie getrennt zu bearbeiten.</p>
        <div class="dep">
          <span class="chip real">Training</span>
          <div class="dep-arrows"><span>Modell zum Testen →</span><span>← Trainingsdaten, Rückmeldung</span></div>
          <span class="chip sim">Simulation</span>
          <p>Beides muss auf denselben Mietservern laufen – das ging nur mit viel Absprache.</p>
        </div>
        <ol class="together ${k >= 1 ? 'on' : 'off'}">
          <li><b>1–2 × pro Woche treffen</b> privat, alle drei an einem Tisch</li>
          <li><b>Probleme gemeinsam besprechen</b> bevor jemand losprogrammiert</li>
          <li><b>Zusammen an einem Rechner coden</b> Fehler fallen sofort auf – oder entstehen gar nicht</li>
        </ol>`,
      state: () => ({ cam: cam([0.9, 1.55, 2.3], [0, 1.0, 0.35], 38, 0.26) }),
      source: 'Kap. 1.4 der Ausarbeitung (tatsächliche Arbeitsteilung) · Erfahrung der Projektgruppe',
      notes: `(1:15) Ende Mai haben wir die ursprüngliche Aufteilung verworfen. Es hat keinen Sinn gemacht, die Bereiche getrennt zu bearbeiten, weil fast alles miteinander verbunden war:
Das Training braucht die Simulation, um ein Modell überhaupt zu testen. Die Simulation braucht Modelle und Trainingsdaten. Und beides musste auf denselben gemieteten Servern laufen – dafür mussten wir uns ständig absprechen.
[Klick] Deshalb haben wir uns ab Ende Mai ein- bis zweimal pro Woche privat getroffen. Zuerst haben wir die Probleme gemeinsam besprochen, dann zusammen an einem Rechner programmiert.
Der Vorteil: Wenn drei Leute auf denselben Code schauen, fallen Fehler sofort auf – viele sind so gar nicht erst entstanden.`,
    },
    {
      id: 'werkzeuge',
      kicker: 'Zusammenarbeit · Werkzeuge',
      time: 60,
      steps: 1,
      html: () => `
        <h2>Was uns als Team zusammengehalten hat</h2>
        <div class="cards4 hw">
          <div><b>Laborbuch</b><span>Jede Messung als nummerierter Lauf mit Annahme und Ergebnis – 97 Läufe, alles nachvollziehbar.</span></div>
          <div><b>Ein Repository</b><span>Code, Anleitungen und Ergebnisse an einem Ort. Jede Doku-Seite beginnt mit einer Kurzfassung.</span></div>
          <div class="sim"><b>Ein Einstieg: ./run.sh</b><span>Ein Menü führt zu jedem Ablauf – auch durch Skripte, die man nicht selbst geschrieben hat.</span></div>
          <div class="sim"><b>KI-Assistenz</b><span>Claude Code in VS Code, mit Projektanweisungen im Repository.</span></div>
        </div>`,
      state: () => ({ cam: cam([-2.2, 1.9, 3.3], [-0.9, 1.0, 0.3], 38, 0.0) }),
      source: 'Kap. 1.3, 3 und 8.4 der Ausarbeitung · docs/ergebnisse/diagnose-chronik.md',
      notes: `(1:00) Neben den Treffen haben uns vier Werkzeuge zusammengehalten.
Das Laborbuch: Jede Messung bekommt eine Laufnummer, mit Annahme und Ergebnis. Bis Oktober sind das 97 Läufe. Wenn sich später eine Annahme als falsch herausstellte, konnten wir genau sagen, welche Ergebnisse betroffen sind.
Ein gemeinsames Repository mit der ganzen Doku. Jede Seite beginnt mit einer Kurzfassung, damit man schnell findet, was man sucht.
./run.sh: Am Anfang konnte praktisch nur der Autor ein Skript starten – zu viele Schalter. Das Menü führt jetzt zu jedem Ablauf und zeigt den direkten Befehl. Das ist auch der Einstieg für Nachfolger.
Und KI-Assistenz: Code, Auswertungen und Doku sind mit Claude Code entstanden, mit Projektanweisungen im Repository.`,
    },
    {
      id: 'bausteine',
      kicker: 'Die Bausteine',
      time: 75,
      steps: 1,
      html: () => `
        <h2>301 Demonstrationen, zwei Modelle, vier Kameras</h2>
        <p class="lede">Ein öffentlicher Datensatz echter Teleoperation, GR00T in zwei Generationen und vier Kamerabilder je Zeitschritt.</p>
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
      notes: `(1:15) Der Datensatz kommt von Unitree selbst: 301 per Teleoperation aufgezeichnete Episoden, in denen der G1 Würfel stapelt.
Seit Lauf 3 trennen wir nach Episoden: 240 fürs Training, 61 bleiben für die Bewertung zurück.
Die Bilder an den Monitoren sind echte Kamerabilder aus dem Datensatz – genau das sieht das Modell.
N1.6 ist unser Standard; N1.7 läuft als paralleler Pfad mit neuem Sprach-Bild-Rückgrat. (Optional Sprecherwechsel: die N1.7-Migration hat Matthias Späth gemacht.)`,
    },
    {
      id: 'pipeline',
      kicker: 'Der Weg eines Modells',
      time: 75,
      steps: 3,
      html: (k) => `
        <h2>Ein Kreis vom Datensatz bis zum Test</h2>
        <p class="lede">Ein einziges Docker-Image lädt die Daten, konvertiert sie und trainiert – lokal, auf vast.ai und auf KISSKI.</p>
        <ol class="steps">
          <li class="${k >= 0 ? 'on' : ''}"><b>Daten</b> 301 Demos von Hugging Face, LeRobot v3.0 → v2.1</li>
          <li class="${k >= 1 ? 'on' : ''}"><b>Training</b> im Container auf KISSKI, Checkpoint auf Hugging Face</li>
          <li class="${k >= 2 ? 'on sim' : ''}"><b>Test</b> Policy-Server und Simulation in Isaac Lab</li>
        </ol>`,
      state: (k) => ({ loop: [0.17, 0.47, 0.764][k], loopFlow: true, cam: cam([0.0, 5.8, 6.5], [0.0, 0.1, 0.25], 38, 0.21), camDur: 2.4 }),
      source: 'docs/schnittstellen.md · Kap. 3 der Ausarbeitung',
      notes: `(1:15) Der Ring auf dem Boden ist unser Weg. Bernstein steht für echte Daten, Cyan für die Simulation.
Schritt 1: Download des Datensatzes von Hugging Face und Konvertierung vom neuen LeRobot-Format v3.0 ins Format v2.1, das GR00T erwartet.
[Klick] Schritt 2: Training in einem einzigen Container, konfiguriert nur über Umgebungsvariablen. Dasselbe Image läuft lokal, auf gemieteten GPUs bei vast.ai und auf dem KISSKI-Cluster der GWDG. Der fertige Checkpoint landet auf Hugging Face.
[Klick] Schritt 3: Ein Policy-Server lädt den Checkpoint, die Simulation in Isaac Lab auf dem IKR-Server testet ihn. Sie sehen: Der Kreis ist noch nicht geschlossen – dazu gleich mehr.`,
    },
    {
      id: 'messen',
      kicker: 'Zwei Arten zu messen',
      time: 60,
      steps: 2,
      html: (k) => `
        <h2>Erst im Closed Loop schließt sich der Kreis</h2>
        <div class="loopcards">
          <div class="real"><i>Open Loop</i><b>Vorhersagen vergleichen</b><span>Das Modell sieht eine echte Aufnahme und sagt die nächsten 16 Schritte voraus. Wir vergleichen nur mit der Demo – der Kreis bleibt offen.</span></div>
          <div class="sim ${k >= 1 ? 'on' : 'off'}"><i>Closed Loop</i><b>Selbst ausführen</b><span>Die Simulation führt die Bewegung aus und schickt neue Bilder. Das Modell sieht die Folgen seiner eigenen Aktionen – kleine Fehler schaukeln sich auf.</span></div>
        </div>
        <p class="note ${k >= 1 ? 'on' : 'off'} loopnote">Alle 267 ms eine Anfrage, Antwort nach ~88 ms – an der Geschwindigkeit liegt es nicht.</p>`,
      state: (k) => ({
        loop: k ? 1 : 0.764, loopGap: true, loopFlow: true,
        anim: { real: k ? 'probe' : 'idle' },
        cam: cam([0.0, 5.8, 6.5], [0.0, 0.1, 0.25], 38, 0.21),
      }),
      source: 'Kap. 2 (Begriffe), Kap. 3 (Policy-Server, Latenz) · docs/schnittstellen.md',
      notes: `(1:00) Bevor wir Zahlen sehen, ein Begriffspaar, an dem der ganze Vortrag hängt.
Trainiert wird per Behavior Cloning: Das Modell lernt, zu jedem beobachteten Zustand die demonstrierte Aktion vorherzusagen. Der Trainings-Loss misst also Nachahmung, nicht Erfolg.
Open Loop: Das Modell sieht eine echte, zurückgehaltene Aufnahme und sagt die nächsten 16 Schritte voraus. Wir vergleichen nur – im nächsten Schritt kommt wieder die Aufnahme. Der Kreis bleibt offen, Fehler summieren sich nicht.
[Klick] Closed Loop: Jetzt schließt sich der Kreis. Die Simulation schickt Bilder und Gelenkwinkel an den Policy-Server, der antwortet mit 16 mal 28 Gelenkzielen, 8 davon werden ausgeführt, dann wird neu gefragt. Das nächste Bild hängt von der eigenen Aktion ab.
Budget pro Abfrage 267 ms, gemessen 88 ms – an der Latenz scheitert es also nicht.`,
    },
    {
      id: 'training',
      kicker: 'Training',
      time: 75,
      steps: 2,
      panel: 'right',
      html: (k) => `
        <h2>Auf echten Bildern: beide Modelle gleichauf</h2>
        <div class="kpis">
          <div class="real"><b data-count="44000">44 000</b><span>Trainingsschritte je Modell</span></div>
          <div><b><em data-count="4">4</em> × A100</b><span>auf dem KISSKI-Cluster</span></div>
          <div class="real"><b>240 / 61</b><span>Episoden für Training / Test</span></div>
          <div><b>1,6 ×</b><span>schneller: N1.7 in 7 h 53 min statt 12 h 27 min</span></div>
        </div>
        <p class="note ${k >= 1 ? 'on' : 'off'} kpinote">N1.7 lernt früher, am Ende liegen beide gleichauf: 0,00482 gegen 0,00512, Unterschied nicht signifikant (p = 0,25).</p>
        <figure class="panel right wide">${PresCharts.valMse({ animate: true, focus: k >= 1 })}
          <figcaption>Fehler auf 20 zurückgehaltenen Test-Episoden (je 750 Schritte) · Lauf 3 (N1.6), Lauf 4 (N1.7) · kleiner ist besser</figcaption>
        </figure>`,
      state: () => ({ show: ['monitors'], anim: { real: 'stack' }, cam: cam([-2.2, 1.9, 3.3], [-0.9, 1.0, 0.3], 38, 0.0) }),
      source: 'val_mse_lauf3_lauf4.csv · docs/ergebnisse/lauf4-n17-vergleich.md §5 · Kap. 5.1',
      notes: `(1:15) Links die Eckdaten: Jedes Modell trainiert 44 000 Schritte auf vier A100-GPUs des KISSKI-Clusters. 240 Episoden sind fürs Training, 61 halten wir für die Bewertung zurück.
Rechts der Fehler auf diesen zurückgehaltenen Episoden, Open Loop: Das Modell sieht eine echte Aufnahme und sagt die nächsten Aktionen voraus, wir vergleichen mit dem, was der Mensch getan hat. Kleiner ist besser.
N1.6 wird bis Schritt 44 000 stetig besser. Eine frühere Messung auf nur 6 Episoden hatte ein Optimum bei 30 000 gezeigt – die Nachmessung mit 20 Episoden hat das widerlegt.
[Klick] N1.7 lernt früher – bei 10 000 und 20 000 Schritten signifikant besser –, landet am Ende aber gleichauf. Und es trainiert 1,6-mal so schnell.
Kurz: Das Training funktioniert. Die Frage ist, ob das Modell im Regelkreis greift.`,
    },
    {
      id: 'sim',
      kicker: 'Ab in die Simulation',
      time: 60,
      steps: 3,
      layout: 'top',
      html: (k) => `
        <h2>Gleiche Policy, andere Welt</h2>
        <p class="lede">Ohne Roboter bewerten wir in Isaac Lab: Die Policy sieht jetzt gerenderte Bilder und steuert den simulierten G1.</p>
        ${k >= 1 ? compare(k) : ''}`,
      state: (k) => ({ sep: S1, labels: k === 0, seam: true, scan: k === 0, cam: cam([0, 2.0, 5.2], [0, 0.75, 0.3]) }),
      source: 'latex/figures/sim/*_cam_left_high.png · Szene aus Lauf 70',
      interactive: true,
      notes: `(1:00) Jetzt spaltet sich die Welt: links die echte, aus der die Trainingsdaten stammen, rechts die Simulation, in der wir bewerten – der Zwilling wird gerade nachgebaut.
Im geschlossenen Regelkreis bekommt die Policy die gerenderten Kamerabilder und den Gelenkzustand, schickt Aktionen, die Simulation rechnet weiter.
[Klick] Mit dem Regler sieht man den Unterschied derselben Kopfkamera: echt gegen simuliert.
[Klick] Die angeglichene Szene aus Lauf 70: breiterer Tisch, graue Arme, korrigierte Handgelenkkamera. Näher dran, aber nicht gleich – das wird gleich wichtig.`,
    },
    {
      id: 'null',
      capture: 3.6, // s Simulationszeit bis zum Standbild (Export)
      kicker: 'Ergebnis im Regelkreis',
      time: 60,
      steps: 1,
      html: () => `
        <h2>Die Hand kommt hin, greift aber nicht</h2>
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
      notes: `(1:00) Das ist das ehrliche Ergebnis ohne weitere Maßnahmen: In 16 von 20 Episoden erreicht die Hand den Würfel, angehoben wird er nie. N1.7 ist noch schwächer.
Die Animation zeigt das typische Bild: hinfahren, Hand kaum schließen, Würfel anschubsen.
Die Frage war jetzt nicht mehr, wie wir es zum Laufen bringen, sondern warum es nicht greift.`,
    },
    {
      id: 'eingrenzen',
      kicker: 'Fehlersuche',
      time: 60,
      steps: 1,
      html: () => `
        <h2>Eingrenzen: ein Test pro Baustein</h2>
        <p class="lede">Statt zu raten, haben wir jeden Baustein einzeln geprüft.</p>
        <ul class="checks">
          <li class="ok"><i>✓</i><b>Modellaufruf</b><span>Basismodell auf RoboCasa: 47,7 % (veröffentlicht 47,8 %)</span></li>
          <li class="ok"><i>✓</i><b>Modell auf echten Bildern</b><span>folgt den Demonstrationen (Open Loop)</span></li>
          <li class="bad"><i>✗</i><b>Szene ohne Modell</b><span>Demo abgespielt: nur 1 von 16 hebt an <em>→ Ursache 1</em></span></li>
          <li class="bad"><i>✗</i><b>Modell auf Sim-Bildern</b><span>Hand-Fehler 13-mal so groß <em>→ Ursache 2</em></span></li>
        </ul>`,
      state: () => ({ sep: S1, cam: cam([2.05, 1.72, 1.95], [1.2, 0.97, 0.3], 30, 0.24) }),
      source: 'Kap. 5.2–5.4 der Ausarbeitung · Läufe 57, 66 · docs/ergebnisse/basismodell-referenz-eval.md',
      notes: `(1:00) Hier haben wir das Vorgehen gewechselt: vom Ausprobieren zum Eingrenzen. Jeder Test prüft genau einen Baustein.
Erstens der Modellaufruf: Das nicht nachtrainierte Basismodell erreicht mit unserer Kette auf der Referenzaufgabe RoboCasa 47,7 % – veröffentlicht sind 47,8 %. Die Kette stimmt.
Zweitens das Modell selbst: Auf echten Bildern folgt es den Demonstrationen, das haben wir beim Training gesehen.
Drittens die Szene ohne Modell: Wir spielen die aufgezeichneten Bewegungen einfach ab. Selbst das hebt nur in einer von 16 Episoden an – das ist Ursache 1.
Viertens das Modell auf Sim-Bildern: Der Fehler bei den Handbewegungen wird 13-mal so groß – Ursache 2. Beide schauen wir uns jetzt an.`,
    },
    {
      id: 'registrierung',
      capture: 4.0, // s Simulationszeit bis zum Standbild (Export)
      kicker: 'Ursache 1 · Würfellage',
      time: 80,
      steps: 2,
      html: (k) => `
        <h2>Die Würfel liegen 3 cm daneben</h2>
        <p class="lede">In der Sim liegen die Würfel je Seite ~3 cm zu weit innen. Korrigiert hebt die abgespielte Demo 6/20 = 30 % statt 1/16.</p>
        ${k >= 1 ? `<figure class="panel bottomleft heat">${PresCharts.heatmap()}
          <figcaption>Demo-Wiedergabe („Orakel“), angehoben (lifted_clear) von 8 Episoden je Versatz · Lauf 62</figcaption></figure>` : ''}`,
      state: () => ({
        sep: S1,
        cam: cam([2.05, 1.72, 1.95], [1.2, 0.97, 0.3], 30, 0.24),
        anim: { sim: 'shift' },
        show: ['shift'],
        restart: true,
      }),
      source: 'orakel_versatz_lauf62.csv · Läufe 57–62, 69 (KI 12–54 %)',
      notes: `(1:30) Erster Test ohne Modell: Wir spielen die aufgezeichneten Bewegungen eines Menschen einfach ab – das „Orakel“. Selbst das hebt kaum etwas, 1 von 16.
Die Hand greift jedes Mal ein paar Zentimeter daneben. Also haben wir die Würfel systematisch verschoben.
[Klick] Ergebnis des Sweeps: ohne Seitenkorrektur 0 von 24, mit 3 cm nach außen 5 von 8. Auf allen 20 Testlagen danach 6 von 20, also 30 %, Konfidenzintervall 12 bis 54 %.
Die Ursache des Versatzes ist offen; die Korrektur stimmt nur im Mittel. Aber erst ab hier misst der Regelkreis überhaupt etwas.`,
    },
    {
      id: 'domain-gap',
      kicker: 'Ursache 2 · Domain-Gap',
      time: 75,
      steps: 2,
      html: (k) => `
        <h2>Mit Sim-Bildern ist das Modell fast blind</h2>
        <p class="lede">Gleicher Zustand, gleiche Aufgabe – nur das Kamerabild wird getauscht. Gemessen: wie weit die Handbewegung von der Demo abweicht.</p>
        <p class="note ${k >= 1 ? 'on' : 'off'} gapnote">Szene angeglichen (Lauf 70): Fehler −40 %, aber immer noch 8-mal so groß wie mit echtem Bild.</p>
        <figure class="panel right blind">
          <div class="brow real"><img src="${img('real_left_high')}" alt=""><div><b>Echtes Bild</b><i style="--w:6%"></i></div><em>×1</em></div>
          <div class="brow sim"><img src="${img('sim_left_high')}" alt=""><div><b>Sim-Bild</b><i style="--w:80%"></i></div><em>×13</em></div>
          <div class="brow black"><span class="blk"></span><div><b>Schwarzes Bild</b><i style="--w:100%"></i></div><em>kein Bild</em></div>
          <figcaption>Fehler der Handbewegung (MSE), N1.6 · echt 0,0020 und Sim 0,0269: Lauf 66, 8 Episoden · schwarz 0,0338: Lauf 65, 9 Test-Episoden · N1.7: ×36</figcaption>
        </figure>`,
      state: () => ({ sep: S1, cam: cam([2.3, 1.6, 4.4], [2.0, 0.8, 0.4], 38, 0.21) }),
      source: 'Läufe 65, 66 (N1.6 vision-v2 @30 000, N1.7 @44 000), Lauf 70 · Kap. 5.4',
      notes: `(1:15) Zweite Ursache, und die wichtigere. Wir nehmen exakt denselben Zustand aus dem Datensatz und tauschen nur das Kamerabild: einmal das echte, einmal das gerenderte aus der Simulation.
Mit dem echten Bild weicht die Handbewegung kaum von der Demo ab. Mit dem Sim-Bild ist der Fehler 13-mal so groß – bei N1.7 sogar 36-mal.
Und jetzt der Vergleich, der es auf den Punkt bringt: Mit einem komplett schwarzen Bild ist der Fehler kaum größer. Für das Modell sind unsere Sim-Bilder also fast so gut wie gar keine Bilder. Es greift, weil es sieht – und in der Simulation sieht es praktisch nichts Brauchbares.
[Klick] Wir haben die Szene ans Echtbild angeglichen: breiterer Tisch, neue Handgelenkkamera. Das bringt 40 %, aber es bleibt 8-mal so groß. Am Szenenbau allein ist das nicht zu lösen.`,
    },
    {
      id: 'cotraining',
      kicker: 'Gegenmaßnahme · Co-Training',
      time: 80,
      steps: 2,
      html: (k) => `
        <h2>Co-Training: Sim-Bilder ins Training mischen</h2>
        <p class="lede">Wir spielen 187 Trainings-Episoden in der Simulation ab und filmen sie. Jedes siebte Trainingsbeispiel ist danach ein Sim-Bild.</p>
        <div class="mix">${['cam_left_high', 'cam_right_high', 'real_left_high', 'cam_left_wrist', 'cam_right_high', 'cam_right_wrist'].map((x) => `<img src="${img(x)}" alt="">`).join('')}<img class="s" src="${img('sim70_left_high')}" alt=""></div>
        <div class="deltas ${k >= 1 ? 'on' : 'off'}">
          <div><i>N1.6 · Fehler auf Sim-Bildern</i><b>−53 %</b><span>0,0221 → 0,0104</span></div>
          <div><i>N1.7 · Fehler auf Sim-Bildern</i><b>−82 %</b><span>0,0666 → 0,0123</span></div>
          <p>Preis: N1.6 wird auf Echtbildern etwas schlechter (0,0014 → 0,0021), N1.7 nicht.</p>
        </div>`,
      state: () => ({ sep: S2, show: ['cards'], cam: cam([-0.2, 1.75, 3.9], [0.15, 1.1, 0.3], 40, 0.25) }),
      source: 'gate_mse_haende.csv (4-cm-Sim-Bilder, Mittel über 3 Seeds, alle @44 000) · Läufe 72–76, 80, 83, 92',
      notes: `(1:20) Wenn das Modell die Sim-Bilder nicht kennt, zeigen wir sie ihm. Wir spielen 187 Trainings-Episoden in der Simulation ab, filmen sie mit allen vier Kameras und mischen sie ins Training – jedes siebte Beispiel ist dann ein Sim-Bild. Das sehen Sie hier: Bilder aus der Simulation wandern in die Trainingsdaten.
Vier Trainings auf KISSKI, je 44 000 Schritte: N1.6 und N1.7, je mit 5- und 4-cm-Würfeln.
[Klick] Ergebnis auf zurückgehaltenen Sim-Bildern: Der Fehler der Handbewegung sinkt bei N1.6 um gut die Hälfte, bei N1.7 um über 80 %.
Der Preis: N1.6 wird auf Echtbildern etwas schlechter, N1.7 nicht. Ob das am echten Roboter stört, kann nur ein Robotertest zeigen.`,
    },
    {
      id: 'griffe',
      capture: 5.6, // s Simulationszeit bis zum Standbild (Export)
      kicker: 'Erste Griffe',
      time: 80,
      steps: 1,
      html: () => `
        <h2>Die Policy greift zum ersten Mal</h2>
        <div class="grip-big"><b class="sim" data-count="2">2</b><span>von 60 Versuchen<br>frei angehoben</span></div>
        <div class="dots">${Array.from({ length: 60 }, (_, i) => `<i class="${i < 2 ? 'hit' : ''}" style="--d:${i * 18}ms"></i>`).join('')}</div>
        <div class="dots-legend"><span><i class="hit"></i>angehoben</span><span><i></i>Würfel berührt, nicht gegriffen</span></div>
        <div class="span-meter"><span>Wie weit öffnet die Hand? (Anteil der Demo)</span>
          <div class="sm-row"><em>vorher</em><i style="--w:25%"></i><b>25 %</b></div>
          <div class="sm-row sim"><em>jetzt</em><i style="--w:73%"></i><b>73 %</b></div>
        </div>
        <p class="tag">Ein Startsignal, kein Durchbruch: gegen 0 von 20 ohne Co-Training statistisch nicht trennbar.</p>`,
      state: () => ({
        sep: S2,
        anim: { sim: 'grasp' },
        restart: true,
        show: ['griff'],
        cam: cam([1.7, 1.45, 3.0], [1.45, 1.1, 0.4], 38, 0.24),
      }),
      source: 'closed_loop.csv · Läufe 88, 96, 97 · Standbild Lauf 88, Ep. 5',
      notes: `(1:20) Das ist der Moment, auf den die ganze Reise hinausläuft: Rechts ein echtes Standbild aus der Simulation, Lauf 88, Episode 5 – die linke Hand hält den roten Würfel in der Luft. Die Animation daneben ist nachgestellt.
Links jeder Punkt ein Versuch, 60 Testlagen. In allen 60 berührt die Hand den Würfel, in zweien hebt sie ihn frei an.
Deutlich ist die Veränderung der Hand: Sie öffnet sich jetzt auf 73 % der Spanne aus den Demonstrationen, vorher waren es 25 % – p = 5 · 10⁻⁶.
Aber ehrlich: 2 von 60 gegen 0 von 20 ist statistisch nicht zu trennen. Es ist ein Startsignal, kein Durchbruch.`,
    },
    {
      id: 'stufen',
      kicker: 'Wo es hängt',
      time: 60,
      steps: 1,
      html: () => `
        <h2>Berühren fast immer, greifen selten, stapeln nie</h2>
        <div class="funnel">
          <div class="fh"><span></span><em class="g">ohne Co-Training</em><em class="c">mit Co-Training</em></div>
          ${[['erreicht', 'Finger ≤ 4 cm am Würfel', 16, 58], ['berührt', 'Würfel > 1 cm verschoben', 17, 60], ['angehoben', 'frei in der Luft, Hand dran', 0, 2], ['gestapelt', 'fertiger Turm', 0, 0]].map(([n, d, a, b], i) => `
          <div class="fr${i === 2 ? ' hot' : ''}" style="--d:${i * 160}ms"><span><b>${n}</b><small>${d}</small></span>
            <div class="fb g"><i style="--w:${(a / 20) * 100}%"></i><em>${a}/20</em></div>
            <div class="fb c"><i style="--w:${(b / 60) * 100}%"></i><em>${b}/60</em></div></div>`).join('')}
          <p class="fmark">Hier hängt es: Die Hand kommt hin, aber der Griff gelingt selten.</p>
        </div>`,
      state: () => ({
        sep: S2,
        anim: { sim: 'miss' },
        restart: true,
        cam: cam([1.9, 1.5, 2.3], [1.05, 1.0, 0.35], 38, 0.3),
      }),
      source: 'closed_loop.csv · Lauf 82 (ohne, 5-cm-Würfel) und Läufe 88+97 (mit, 4-cm-Würfel) · 120 s je Episode',
      notes: `(1:00) Die Stufen im Überblick, von oben nach unten immer schwerer: erreicht heißt Fingerkuppe höchstens 4 cm vom Würfel, berührt heißt Würfel mehr als 1 cm verschoben, angehoben heißt frei in der Luft mit der Hand daran, gestapelt ist der fertige Turm.
Grau ohne, Cyan mit Co-Training. Hinkommen und berühren klappt fast immer. Dann bricht es ein: Angehoben wird selten, gestapelt nie. Das Problem ist also der Griff selbst – genau das zeigt die Animation rechts.
Achtung: Die Bedingungen unterscheiden sich in Würfelgröße und Episodenzahl; vergleichbar sind nur die großen Unterschiede.`,
    },
    {
      id: 'cosmos',
      kicker: 'Ausblick · Cosmos',
      time: 60,
      steps: 3,
      html: (k) => `
        <h2>Cosmos: echte Videos neu einfärben</h2>
        <p class="lede">Statt Sim-Bilder zu rendern, verändert ein KI-Modell das Aussehen echter Videos. Die Bewegung bleibt – die aufgezeichneten Aktionen passen unverändert.</p>
        <div class="cflow">
          <figure class="on"><img src="${img('cosmos_orig')}" alt=""><figcaption>Original</figcaption></figure>
          <span class="arr ${k >= 1 ? 'on' : ''}">→</span>
          <figure class="${k >= 1 ? 'on' : ''}"><canvas data-edges="cosmos_orig" width="320" height="240"></canvas><figcaption>Kanten halten Roboter, Würfel, Tisch fest</figcaption></figure>
          <span class="arr ${k >= 2 ? 'on' : ''}">→<small>„warmes Licht, Holztisch“</small></span>
          <figure class="${k >= 2 ? 'on' : ''} var"><img src="${img('cosmos_var')}" alt=""><figcaption>Cosmos-Variante</figcaption></figure>
        </div>
        <p class="tag">Einmal komplett gelaufen (2 Episoden × 3 Varianten) · ein Training damit steht aus</p>`,
      state: (k) => ({
        tableWood: k >= 2,
        warm: k >= 2,
        anim: { real: 'stack' },
        cam: cam([0.6, 1.6, 2.6], [0, 1.05, 0.3], 38, 0.27),
      }),
      source: 'latex/figures/cosmos/ep000_f450_*.png · Kap. 6 · Teilprojekt Maximilian Berger',
      notes: `(1:00) Zweite Quelle zusätzlicher Bilder, Teilprojekt von Maximilian Berger (optional Sprecherwechsel).
Statt Sim-Bilder zu rendern, nimmt Cosmos-Transfer die echten Videos und ändert nur das Aussehen.
[Klick] Dafür werden aus jedem Bild die Kanten berechnet. Sie halten Roboter, Würfel und Tisch an ihrer Stelle fest.
[Klick] Ein Textprompt beschreibt den neuen Stil – hier warmes Licht und ein Holztisch. Weil die Bewegung identisch bleibt, passen die aufgezeichneten Aktionen unverändert. Das ist Domain Randomization auf echten Daten.
Stand: einmal komplett gelaufen, 2 Quell-Episoden mal 3 Varianten, rund 65 GB Grafikspeicher. Ein Training damit steht aus.`,
    },
    {
      id: 'grenzen',
      kicker: 'Grenzen und nächste Schritte',
      time: 70,
      steps: 1,
      html: () => `
        <h2>Kein Turm, kein Robotertest</h2>
        <p class="lede">Gestapelt: 0. Alles stammt aus der Simulation. Griffraten aus 20–60 Episoden sind kaum trennbar.</p>
        <ol class="next">
          <li><b>Robotertest</b> Co-Training-Modell gegen vision-v2 am echten G1</li>
          <li><b>Griffrate heben</b> mehr Render-Episoden oder RL</li>
          <li><b>Metriken schärfen</b> Gate-Schwelle, Kontaktkriterium</li>
        </ol>`,
      state: () => ({ sep: S2, labels: true, anim: { sim: 'miss' }, restart: true, cam: cam([0.2, 2.2, 5.4], [0, 0.85, 0.3], 38, 0.2) }),
      source: 'next-steps.md §2 (Punkte 3, 4, 5, 7) · Kap. 7',
      notes: `(1:15) Die Grenzen, als Erkenntnis: Kein Würfel wurde gestapelt. Alle Aussagen zur Aufgabe stammen aus der Simulation. Ohne Treffer in 20 Episoden reicht das 95-%-Intervall bis 17 % – kleine Griffraten sind nicht unterscheidbar.
Dazu Schwächen der Metriken: „angehoben“ zählt auch einen Würfel, der nur auf einem anderen liegt; Treffer bestätigen wir im Video. Die Gate-Schwelle lassen auch alte Modelle durch.
Nächste Schritte in dieser Reihenfolge: erstens der Robotertest, er entscheidet, ob der Echtbild-Verlust von N1.6 tragbar ist. Zweitens die Griffrate heben – nach unserer vorab festgelegten Regel mit mehr Render-Episoden, alternativ RL, das jetzt erstmals ein Startsignal hat. Drittens Gate und Erfolgskriterium nachschärfen.`,
    },
    {
      id: 'verlauf',
      kicker: 'Rückblick · Verlauf',
      time: 55,
      steps: 1,
      layout: 'timeline',
      html: () => `
        <h2>Erst die Rechenleistung, dann der Fortschritt</h2>
        <div class="panel tl">
          <div class="tl-months">${['April', 'Mai', 'Juni', 'Juli', 'August', 'September', 'Oktober'].map((m) => `<span>${m}</span>`).join('')}</div>
          <div class="tl-lane"><i>Rechnen</i>
            <b class="rent" style="--a:0;--b:4">Mietkarten · vast.ai, trooper.ai · ~100 € privat</b>
            <b class="kis" style="--a:1;--b:7">KISSKI · 4× A100 · Training</b>
            <b class="ikr" style="--a:3;--b:7">IKR-Server · 2× RTX PRO 6000 · Simulation</b>
          </div>
          <div class="tl-events">
            <p style="--m:0">Start, drei Stränge · eigene Windows-Rechner reichen nicht</p>
            <p style="--m:1">KISSKI frei · Container-Pipeline · Lauf 1</p>
            <p style="--m:2">Lauf 2 · erste Sim-Eval 0/20</p>
            <p style="--m:3">RoboCasa-Check der Inferenz</p>
            <p style="--m:4">Isaac Sim 6.0 · Lauf 3 · N1.7-Pfad · Geometrie korrigiert</p>
            <p style="--m:5">Image je GR00T-Generation · Cosmos-Pipeline</p>
            <p class="hot" style="--m:6">Lauf 4 · beide Blocker gemessen · Co-Training</p>
          </div>
        </div>`,
      state: () => ({ sep: S2, cam: cam([0.0, 1.25, 4.4], [0, 0.42, 0.3], 38, 0) }),
      source: 'Kap. 2 (Rechenumgebungen), Kap. 8 (Verlauf, Ressourcen, Projektkarte) · docs/historie.md',
      notes: `(0:55) Kurzer Blick zurück: Das Projekt lief von April bis November, die Messungen bis Oktober.
Die ersten zwei Monate brachten wenig sichtbaren Fortschritt. Unsere eigenen Rechner unter Windows haben 8 bzw. 12 GB Grafikspeicher, GR00T braucht schon bei kleinster Batchgröße 24 GB, und die Simulation lief dort nicht. Ab Mai lief deshalb alles unter Linux in Containern, größere Versuche auf gemieteten Karten – rund 100 Euro aus eigener Tasche.
Ab Mai trug KISSKI das Training, 44 000 Schritte in 8 bis 12 Stunden. Rendern kann der Cluster aber nicht, A100 und H100 haben keine RT-Kerne. Die Simulation lief ab Juli auf dem IKR-Server; dessen Blackwell-Karten haben im August den Umstieg auf Isaac Sim 6.0 erzwungen.
Der eigentliche Durchbruch in der Diagnose kam im Oktober: beide Blocker gemessen, dann Co-Training.`,
    },
    {
      id: 'fehler',
      capture: 3.0,
      kicker: 'Rückblick · Fehler ohne Fehlermeldung',
      time: 60,
      steps: 1,
      html: () => `
        <h2>Die teuersten Fehler meldeten sich nicht</h2>
        <div class="cards4">
          <div><b>Split nicht aktiv</b><span>Im ersten Lauf gab es keine zurückgehaltenen Testepisoden: Die Validierungs-Einstellung im GR00T-Code wird nirgends ausgewertet.</span></div>
          <div><b>Kameras um 95–137° falsch ausgerichtet</b><span>Die Prüfung nutzte dieselbe falsche Umrechnung wie die Kamera selbst.</span></div>
          <div class="sim"><b>Hand schloss nie ganz</b><span>Vier Fingergelenke falsch gespiegelt, die Sim kappte die Sollwerte stumm. Becken 0,85 statt 0,764 m. Behoben am 24.08.</span></div>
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
Der Train/Test-Split war im ersten Lauf gar nicht aktiv. Die Sim-Kameras schauten um 95 bis 137 Grad in die falsche Richtung – und unsere Prüfung hat das nicht gemerkt, weil sie dieselbe falsche Umrechnung benutzte.
Am teuersten: Eine Vorzeichenumkehr an vier Fingergelenken. Die Simulation hat die Sollwerte ohne Meldung begrenzt – die Hand konnte bis zum 24. August nie ganz schließen. Das sehen Sie rechts nachgestellt. Alle Greifzahlen davor sind nur innerhalb dieser Geometrie vergleichbar.
Und der 3-cm-Versatz fiel erst auf, als wir die Referenz gemessen haben. Bei Cosmos genauso: OpenCV las die AV1-Videos nicht und lieferte stumm null Frames.
Lehre: Prüfungen müssen testen, was später wirklich passiert – unabhängig vom Code, der geprüft wird.`,
    },
    {
      id: 'lessons',
      kicker: 'Lessons Learned',
      time: 55,
      steps: 1,
      html: () => `
        <h2>Was wir beim nächsten Mal zuerst tun</h2>
        <div class="lesson-main"><b>Zielumgebung zuerst festlegen – und die Trainingsdaten genau dort erzeugen.</b><span>Beide Blocker sind Folgen des Wechsels von echten Daten zur Bewertung in der Simulation (Real-to-Sim).</span></div>
        <ol class="lessons">
          <li><b>Referenz zuerst</b> Erst muss das Demo-Replay die Aufgabe lösen, dann wird die Policy gemessen.</li>
          <li><b>Wirkung messen, nicht Ähnlichkeit</b> SigLIP-Abstand 0,22 sah gut aus (echt–echt 0,27) – die Policy sah trotzdem fast nichts.</li>
          <li><b>Regeln vorab, als Zahl</b> Genug Episoden, feste Seeds, Erfolgskriterium vor dem Lauf festlegen.</li>
          <li><b>Hardware und Zugänge zuerst klären</b> Für jede Teilaufgabe: genug Grafikspeicher, RT-Kerne, fester Zugang.</li>
        </ol>`,
      state: () => ({ sep: S3, seam: true, anim: { real: 'probe', sim: 'grasp' }, orbit: { c: [0, 0.95, 0.3], r: 4.2, h: 2.0, speed: 0.05, phase: 0.25, shift: 0.3 } }),
      source: 'Kap. 8.5 der Ausarbeitung (Lessons Learned) · Läufe 22, 57, 62, 65, 66, 80',
      notes: `(0:55) Wenn wir das Projekt noch einmal anfangen würden, dann so:
Erstens und am wichtigsten: die Zielumgebung am Anfang festlegen und die Trainingsdaten genau dort erzeugen. Wir haben auf echten Daten trainiert und in der Simulation bewertet – beide Blocker kommen aus diesem Wechsel. Ist das Ziel die Simulation, teleoperiert man den simulierten Roboter; ist es der echte Roboter, bewertet man auch dort. Co-Training war nur ein nachträglicher Behelf.
Zweitens: Referenz zuerst. Bis Lauf 56 haben wir Policies gegen eine Referenz von praktisch null gemessen.
Drittens: Wirkung messen, nicht Ähnlichkeit. Der SigLIP-Bildabstand sagte „ähnlich genug“, die Policy verlor auf Sim-Bildern trotzdem so viel wie mit schwarzen Bildern.
Viertens: Regeln vorab und als Zahl. Unser vorregistriertes Gate hat eine Schönfärberei verhindert – aber „deutlich besser“ war nicht als Zahl festgelegt.
Fünftens: Hardware und Zugänge zuerst klären. Mit einer Liste, was jede Teilaufgabe braucht – Grafikspeicher, RT-Kerne, ein fester Zugang –, hätten wir uns die ersten zwei Monate weitgehend gespart.`,
    },
    {
      id: 'fazit',
      kicker: 'Fazit',
      time: 50,
      steps: 2,
      layout: 'center',
      html: (k) => k === 0 ? `
        <div class="goals">
          <div class="ok"><i>✓</i><b>Reproduzierbares Fine-Tuning</b><span>lokal und auf KISSKI; N1.6 und N1.7 auf Echtbildern gleichauf</span></div>
          <div class="ok"><i>✓</i><b>Bewertung ohne Roboter</b><span>erklärt das Scheitern: Würfellage und Domain-Gap gemessen</span></div>
          <div class="ok"><i>✓</i><b>Dokumentierte Übergabe</b><span>Schnittstellen, Anleitung, Laborbuch mit Läufen 1–97</span></div>
          <div class="open"><i>○</i><b>Offen</b><span>kein Turm gestapelt, Robotertest steht aus</span></div>
        </div>` : `
        <h2 class="big">Das Training gelingt. Die Lücke liegt zwischen Trainingsdaten und Bewertung – und sie ist jetzt vermessen.</h2>`,
      state: () => ({ sep: 0, anim: { real: 'stack' }, orbit: { c: [0, 0.55, 0.35], r: 3.6, h: 2.3, speed: 0.06, phase: 0.0, shift: 0 } }),
      source: 'Kap. 9 der Ausarbeitung (Fazit) · Animation zeigt das Ziel, keine Messung',
      notes: `(0:50) Zurück zu den drei Zielen vom Anfang. Erstens: Das Fine-Tuning läuft reproduzierbar, lokal und auf KISSKI; auf echten Bildern folgt das Modell den Demonstrationen, N1.6 und N1.7 gleichauf.
Zweitens: Die Bewertung ohne Roboter steht und erklärt das Scheitern mit zwei gemessenen Ursachen. Drittens: Schnittstellen, Anleitung und das Laborbuch liegen im Repository.
Offen bleibt die Aufgabe selbst: kein Turm, und ob das Modell am echten Roboter greift, wissen wir nicht.
[Klick] Wenn Sie einen Satz mitnehmen: Das Training gelingt. Gescheitert ist es an der Lücke zwischen Daten und Bewertung – und die ist jetzt vermessen. Danke!`,
    },
    {
      id: 'credits',
      kicker: 'Quellen und Lizenzen',
      time: 30,
      steps: 1,
      layout: 'credits',
      html: () => `
        <h2>Quellen, Lizenzen, KI-Nutzung</h2>
        <div class="credits">
          <div><h3>Modelle</h3><p>NVIDIA Isaac GR00T N1.6 und N1.7 (Fork lucam06/Isaac-GR00T) · NVIDIA Cosmos-Transfer2.5 · Lizenzen laut Modellkarten</p></div>
          <div><h3>Daten</h3><p>unitreerobotics/G1_Dex3_BlockStacking_Dataset (Apache-2.0) · eigene Renderdaten luca-mue/g1-dex3-rendered-v3-*</p></div>
          <div><h3>Simulation und Rechnen</h3><p>NVIDIA Isaac Lab / Isaac Sim · KISSKI-Cluster der GWDG · IKR-Server · vast.ai</p></div>
          <div><h3>Diese Präsentation</h3><p>Robotermodell: unitreerobotics/unitree_ros (BSD-3-Clause) · three.js (MIT) · Schrift Inter (SIL OFL 1.1)</p></div>
          <div><h3>KI-Nutzung</h3><p>Code, Auswertungen, Dokumentation und diese Präsentation entstanden mit Claude Code (Anthropic). Jede Zahl ist mit Quelle belegt: presentation/zahlen.md</p></div>
          <div><h3>Repository</h3><p>github.com/Docboter/projektarbeit_humanoider_roboter</p></div>
        </div>`,
      state: () => ({ sep: 0, anim: { real: 'stack' }, orbit: { c: [0, 0.95, 0.35], r: 3.4, h: 2.0, speed: 0.05, phase: 1.2, shift: 0.22 } }),
      source: '',
      notes: `(0:30) Quellen und Lizenzen. Fragen gern – Details zu jeder Zahl stehen mit Laufnummer im Repository.`,
    },
    {
      id: 'danke',
      kicker: 'Abschluss',
      layout: 'title',
      time: 20,
      steps: 1,
      html: () => `
        <img class="logo" src="${img('logo')}" alt="Logo Hochschule Kempten">
        <h1 class="title">Vielen Dank für<br>Ihre Aufmerksamkeit!</h1>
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
      notes: `(0:20) Damit sind wir am Ende des offiziellen Teils. Vielen Dank für Ihre Aufmerksamkeit – und Ihnen, Herr Lorenzen, für die Betreuung.
Wir freuen uns auf Ihre Fragen. Für Details haben wir Backup-Folien vorbereitet (Taste O öffnet die Übersicht).`,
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
        <p class="bnote">Intervalle exakt nach Clopper-Pearson: 0/20 → 0–17 %, 2/60 → 0,4–11,5 % · abgebrochene Episoden zählen nicht · Treffer im Video bestätigt</p>`,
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
        <h2>Rechenumgebungen</h2>
        <table class="btable">
          <tr><th>Eigene Rechner</th><td>RTX 4070 Laptop (8 GB), RTX 5070 (12 GB) · Entwicklung, erste Container-Tests · für GR00T (≥ 24 GB) nicht ausreichend</td></tr>
          <tr><th>Mietkarten</th><td>vast.ai, trooper.ai · erste Trainings- und Sim-Versuche · ~100 € privat bezahlt</td></tr>
          <tr><th>KISSKI (GWDG)</th><td>4 × A100 80 GB, H100 94 GB · SLURM, Apptainer, max. 48 h je Job · Training, Open Loop · ab Mai, Zugang bis Dezember 2026</td></tr>
          <tr><th>IKR-Server</th><td>2 × RTX PRO 6000 (Blackwell) · Simulation, Gate, Rendering · ab Juli, geteilt, häufig VRAM voll</td></tr>
        </table>
        <p class="bnote">Isaac Sim braucht RT-Kerne: A100 und H100 haben keine, die Simulation läuft daher nie auf KISSKI · Blackwell erzwang Isaac Sim 6.0</p>`,
      state: () => ({ sep: S3, orbit: { c: [0, 0.9, 0.2], r: 5.2, h: 2.6, speed: 0.03, phase: 2.8, shift: 0 } }),
      source: 'Kap. 2.3 der Ausarbeitung (Rechenumgebungen)',
      notes: `Backup: Hardware und warum Training und Simulation auf verschiedenen Maschinen laufen.`,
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
