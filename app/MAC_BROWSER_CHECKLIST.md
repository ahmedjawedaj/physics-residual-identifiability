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
12. M5 in the Lab: set Model study to "Gauge study", regime R1, model "M5 gauge-fixed · base", draw 301000, trajectory 0, 50 steps, and press Run experiment. Fitted stiffness reads 0.9931 and position RMSE 0.000420. The header shows an amber "Gauge study" tag and "checkpoint matches gauge model manifest". Press Verify in the Evidence tab.
13. Compare with that run open: choose "M2 plain hybrid · base" and press Run matched pair. M2 shows the lower error (0.000086) and fitted k 0.7576. Then choose an original run as the second run. The guard says the inputs differ and offers no ranking.
14. Monitor, Fleet audit, "Gauge study with M5": R1 shows M5 base with k 0.993 and 0 of 10 wrong. R3 shows M5 base at 1.093 with 10 of 10 wrong and M5 k rate x10 at 1.299. "Original 60" still shows 60 models, 16 wrong, 14 flagged.
15. Proof, R1: below the original table the amber box "The gauge fix, M5, in R1" shows M5 base with k 0.993 and three tests. R3 says the extra stiffness is on every spring. Learn, step 04: "Run R2 M2 and M5 live, gauge study" fills a table with three gauge runs.
16. In Lab after a run, Tab to a cart node in the scene (amber outline) and press Enter or Space. The node readout opens. In Proof and Learn, use the Left and Right arrow keys on the step tabs.
