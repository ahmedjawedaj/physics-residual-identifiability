# Mac browser checklist (manual, about five minutes)

Open the exact URL you will use: http://127.0.0.1:3001/ after `bash app/run_physcope.command`.

1. Top bar shows "API online" with the checkpoint count.
2. Lab: pick R2 and a model, press Run experiment. Header shows EXECUTED RUN, a run id, and "checkpoint matches frozen manifest".
3. Drag the time slider. The cart scene, position chart, error chart, heatmap and force chart move together.
4. Evidence tab: press "Verify by recomputing". It reports verified. Press the bundle download and confirm a zip arrives.
5. Raw outputs tab: download the CSV and open it. Row count equals nodes times frames.
6. Run a second model, open Compare, choose the first run. Error overlay and per-node bars appear.
7. In Terminal press Control-C to stop the app. Within a few seconds the page shows an offline banner and Run is disabled. Start the launcher again. The banner clears on its own without a reload.
8. Reload the page. Earlier runs are listed under Runs.
9. Research tab, Gauge lab: pick a regime and method, move the starting k between 0.3 and 1.5. The fitted k chart moves and the two hidden stiffness indices appear. For M2 the "k + slope (identified)" value stays near 1.0 for every start. For M5 at the base setting with start 0.3 (R2) the fitted k is about 0.54, the origin index is near 0.003 and the data-weighted index is 0.488. With start 1.5 the data-weighted index is about 0.01.
10. Same view: the dose-response table shows five rows (x1 to x100) and the exploratory details block opens to 48 rows. Exploratory rows say "p Holm below 0.05" or "not below 0.05", never "rejected". The limits list mentions seed conditioning and that the review was done by a second language model.
11. Keyboard only (no mouse): press Tab once on a fresh load. The "Skip to content" link appears. Press Enter and focus moves into the page. Tab through the left rail, press Enter on Lab, then Tab to the regime, model and Run controls. A cyan ring is visible on every stop, and you never get stuck.
12. In Lab after a run, Tab to a cart node in the scene (amber outline) and press Enter or Space. The node readout opens. In Proof and Learn, use the Left and Right arrow keys on the step tabs.
