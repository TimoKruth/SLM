---
name: read-training-status
description: Prüfe den aktuellen Stand der Trainingskampagnen in diesem SLM-Projekt mit einer schnellen gebündelten Code-Abfrage. Verwenden bei „Status?“, „Wie ist der Stand?“, „Läuft das Training noch?“ oder Fragen zu Fortschritt und bisherigen Ergebnissen der SLM-Experimente. Nur für dieses Projekt, keine allgemeine PR- oder Deployment-Statusabfrage.
---

# Trainingsstatus lesen

Im Stammverzeichnis dieses SLM-Projekts einmal ausführen, bevorzugt mit einem vorhandenen Python-Interpreter mit `psutil`:

```sh
.venv/bin/python .agents/skills/read-training-status/scripts/status.py --project . --resources
```

Ohne Projektinterpreter funktioniert `/usr/bin/python3`; verfügbarer RAM bleibt ohne `psutil` gegebenenfalls unbekannt. Keine Abhängigkeiten installieren. `--resources` ergänzt eine kurze PowerWatch-Abfrage über den vorhandenen globalen Ressourcen-Skill; weglassen, wenn nur der Laufstatus relevant ist.

- Ist das Kampagnenverzeichnis aus dem Gespräch bekannt, mit `--run /absoluter/pfad/zur/kampagne` direkt wählen. Das spart Suche und vermeidet Verwechslungen. Keinen historischen Pfad dauerhaft als „aktuell“ festlegen.
- Ohne `--run` durchsucht das Skript `runs/*/status.json` sowie die Referenzläufe unter `runs/{challenge,replication}-*/{qwen38,qwen4,qwen4-current}/status.json` im angegebenen Projekt. Bei mehreren plausibel aktiven Kampagnen gibt es Kandidaten zurück. Anhand des Gesprächs auswählen und direkt abfragen; keine zufällige Auswahl oder neue Starts.
- Unterstützt die lokalen SLM-Kampagnen mit `status`, `phase`, `stages`, `plan.json` und optional `trials/*/status.json`, `quality.json`, `assessment.json`. Andere Formate als unbekannt behandeln und gezielt prüfen; keine Vollständigkeit vortäuschen. Keine Modellimporte, Checkpoint-Ladevorgänge oder rekursiven Logscans.

## Ergebnis beurteilen

`status.json` ist maßgeblich, ein älterer REPORT.md kann hinterherhinken. Das Skript prüft Heartbeat, Dateialter und Prozesszustand getrennt; eine vorhandene PID ist wegen möglicher Wiederverwendung allein kein Lebenszeichen. Frisches Trainings-Dateialter stützt den Fortschritt, beweist allein aber keinen Tokenzuwachs. Bei Widersprüchen gezielt die betroffene Statusdatei bzw. einen kleinen Log-Tail lesen. Keine Reparatur aus einer Statusfrage ableiten.

Berichte Uhrzeit, abgeschlossene Trainings/Plananzahl, aktive Phase, zusätzliche Tokens, Zeitfortschritt und wesentliche neue Qualitätsergebnisse. Trainingsabschluss bedeutet nicht Abschluss sämtlicher Auswertungen. Ausgaben `stage_budget_end_estimate` sind Schätzungen anhand des Stufenbudgets; Checkpointreserve oder frühzeitiger Abschluss können das Ende vorziehen. Die Kampagnen-Deadline ist die harte Budgetgrenze, keine Fertigstellungsprognose. Fehlende Plananzahl oder ETA offenlassen.

Für Qualitätsaussagen die vorhandenen Scores unverändert nennen und ihre Aggregation nicht als Anzahl richtig gelöster Aufgaben umdeuten. Interne Auswahlsuite und Gegenprüfung getrennt halten. Derselbe Endpunkt zwischen Varianten und Datenreihenfolgen ist vergleichbar; unterschiedliche Suiten nicht direkt gegeneinander rechnen. Batch-Trainingsloss ist kein evaluierter Antwortloss. Zusätzliche und kumulierte Tokens unterscheiden. Keine Signifikanz, externe Übertragung oder bestätigten Gewinner aus einem Zwischenstand behaupten.

Die Minutenmessung trennt Auswertungsvarianten, Präzision, Reihenfolge und Teilmengen. Bei einem Wechsel oder unbekannten Kennzeichen entfällt die Rate. Die Trainingsprognose bezieht sich nur auf übrige Updates und enthält keine Auswertung oder Speicherung.

Für Performancevergleiche `RUN_CONDITIONS.json`/`.md` und aktuelle Leistungseinstellung berücksichtigen. Die Ausgabe nennt die Bedingungsdateien und vorhandenen Paralleljobstatus. Veränderte Überlappung, Leistungseinstellungen und Datenmischung können den Durchsatz beeinflussen. System-GPU ist nicht einem einzelnen Job zuordenbar; Ressourcen-Skill enthält die Messgrenzen.

Vorhandene `historical_inference_speed` in Statusupdates mit Checkpoint und Messumfang nennen. Für den finalen Fresh47-Checkpoint `checkpoint-0215720` sind rund **215 Ausgabetokens/s** aus 66.177 Tokens über 2.536 Prompts in rund 308 Sekunden dokumentiert ([Messbeleg](../../../reports/fresh47-2026-09-18/inference-speed.json)). Dies ist ein historischer Gesamtdurchsatz einschließlich Start, Promptverarbeitung und Scoring, keine isolierte Decoding-Messung und keine CPU-Chat-Prognose. Nicht mit den 5.872 Trainingstokens/s verwechseln oder auf neue Checkpoints übertragen. Fehlende Geschwindigkeitsdaten offenlassen; eine Statusfrage startet keine neue Messung.

Die Abfrage liest ausschließlich. Keine Statusdateien regenerieren, eingefrorene Eingaben ändern, Jobs starten/pausieren oder Dienste neu starten. Antworte kompakt; bei wiederholten Statusfragen neue Entwicklungen hervorheben.

Im Tiefenvergleich läuft der Schrittzähler über alle sechs Varianten.
Die Minutenmessung trennt die Trainingsabschnitte an den 100-Schritt-Prüfungen
und den Modellwechseln. 64 Fragen sind eine Zwischenprüfung, 1.021 die
vollständige Entwicklungsauswertung. Die Zahl verarbeiteter Fragen ist
keine Trefferzahl. Die 216 neuen Vergleichsgruppen bleiben nach dem
einmaligen Vergleich von jeder weiteren Optimierung ausgeschlossen.

Bei `long197` zählt der Schrittzähler über vier Läufe mit je 1.800
Updates. Die Reihenfolge ist 197M, 98M, 98M, 197M. Token und Zielzahlen
beginnen bei jedem Modell neu. Die Laufzeit im Trainingsfortschritt zählt
nur Trainingsschritte. Zwischenprüfungen umfassen 128 Fragen, die
Entwicklungsauswertung 1.021. Beim externen Vergleich sind 1.536
Optionsreihenfolgen genau 768 Fragen. Niemals einen Zwischenstand als
Trefferzahl interpretieren oder die externen Antworten vorzeitig bewerten.

Bei `ablation` zählen 10.800 Schritte über sechs 98M-Läufe. Pro Seed
vergleicht CE die Zielfunktion mit der gespeicherten Margin-Kontrolle.
Slow und Frozen werden jeweils mit CE verglichen. Reihenfolge CE, Slow,
Frozen und umgekehrt. Erst nach vollständiger Entwicklungsauswertung
erscheint ein Lauf in `training.json`. Die 128 Zwischenfragen gehören
zur Entwicklung. Keine externe Auswertung oder automatische Übernahme.

Bei `learning` sind 25.600 Updates auf acht Läufe mit je 3.200 Schritten
verteilt. `difficulty` bewertet Trainingsbatches für die Reihenfolge.
`recall` umfasst 288 Trainingsdiagnosen, `development` 1.021 Fragen.
Wiederholte Fakten und geänderte Instruktionen belegen keine Übertragung.
Abgeschlossene Läufe stehen in `results.json` unter `fits`.

Bei `recall` zählt der gemeinsame Zähler 5.760 Updates in sechs
Adapterläufen. Der unveränderte Start ist keine Trainingsstufe.
Die 576 Abrufe enthalten dieselben 240 Fakten in zwei Formulierungen
sowie 96 ausgelassene Fragen. Nur 30 Entwicklungsfragen werden neu
generiert. Andere Entwicklungsantworten bleiben unverändert.

Bei `acquisition` zählen 6.144 Schritte über 16 Adapter zu je 384
Schritten. `start` ist der unveränderte Kontrolllauf. Ein Adapter lernt
96 Fakten einer Hälfte und sieht die andere Hälfte nur in der Auswertung.
Eine Probe enthält 768 Ausgaben zu 192 Fakten. Je 30 Entwicklungsfragen
separat ausweisen. Weder beide Hälften noch beide Seeds als voneinander
unabhängige Testfragen zählen. Der Minutenleser nutzt bei diesen kurzen
Läufen vier Blöcke zu 50 Updates ab Schritt 250 je Adapter.

Bei `binding` sind 16 Adapter mit je 384 Schritten vorgesehen. Die
zwei Hälften enthalten bereits verwendete Trainingsfragen. Je 768
Proben und 30 Entwicklungsfragen pro Modell. Ladestand, Leistungsfluss
und Zulassungsbedingungen über `.venv/bin/python tools/cycle_health.py
--project .` prüfen. `battery.jsonl` im Lauf enthält die zuletzt
beobachteten Pausen. Netzbetrieb allein schließt Entladung nicht aus.
Eine Pause setzt das Zeitbudget nicht zurück.

Der neue Lauf `binding-cpu-2026-12-31` verwendet dieselben 16 Fits und
6.144 Schritte auf der MLX-CPU. `battery.admission` im Minutenleser
bezieht sich auf GPU-Arbeit. Für den CPU-Lauf gelten eigene konservative
Schwellen aus `fastcycle/cpu_reserve.py` und dem registrierten Protokoll.
Den älteren, ungestarteten Lauf mit STOP nicht als Fortsetzung verwenden.

Bei `reserve_policy=cpu` gelten die Ladestufen 35/30/25 Prozent für
Start, Pause und Stopp. Die Felder unter `battery.admission` und
`battery.blockers` im Minutenleser betreffen weiterhin nur den GPU-Start.
Bei Binding schätzt `fit_projection` die Restzeit ab zwei vollständigen
Adaptern inklusive beider Auswertungen anhand der Dateizeiten. Die
abschließende Prüfung ist nicht enthalten. Die Schätzung kann bei einer
Verlangsamung zu kurz ausfallen. Sie ändert keine Frist.
