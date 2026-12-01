# Tonight's checklist (about 2 hours)

**You don't need ChatGPT, and you don't need to write code.** Everything below happens in your web browser on
neuronpedia.org. Neuronpedia runs the circuit tracer on its own GPUs and shows you the result.

The one piece of code (the toy experiment for slides 11–13) is already done, and its figures are in the deck.
Part 0 is an optional 1-minute check that it still runs.

You'll fill in one file, `case_audit.csv`. The rows and prompts are already in it; you only add numbers and notes.
Open it in Numbers, Excel, Google Sheets or VS Code.

Some Neuronpedia button names below come from its documentation, not from me clicking through the site. If a
label looks different, look for the closest match. The fallback notes say what to do if something doesn't work.

---

## Part 0: Optional check that the toy experiment runs (1 min)

In Terminal:

```bash
cd ~/Documents/ucsd/dsc291/circuit-demos
.venv/bin/python toy_clt_shortcut.py --quick
```

You should see a small table where **PLT shows 100% / 100%** and **CLT shows 0% / 0%** in the "logit via L2" and
"graph predicts swap" columns. That's the result on slide 12. Nothing to save.

---

## Part A: Open the ready-made Dallas graph (10 min)

1. Open this link in Chrome: https://www.neuronpedia.org/gemma-2-2b/graph?slug=gemma-fact-dallas-austin
2. Wait for the graph to load. At the top it should show the prompt *"Fact: The capital of the state containing
   Dallas is"*.
3. Get your bearings:
   - The **right edge** is the output, the model's next-token guesses. Find the node for **" Austin"** and click it.
     The edges that light up are the features that pushed toward "Austin".
   - Hover over or click any feature node to see its description and its top-activating text examples.
   - Look for a node or group described as **Texas**, and one described as **"say Austin"** or **"say a capital"**.
     These are the slide 7 story.
4. **Pin** the Texas node and the say-Austin node: hold **Cmd** and click each one. Pinned nodes appear in the
   **subgraph** panel.
5. **Read the scores.** At the bottom of the subgraph panel are the **replacement score** and **completeness score**.
   Write them down.
6. **Bookmark this page.** The URL saves the pinned nodes, so this exact view is your live demo starting point.
7. Take a screenshot (Cmd+Shift+4, then drag) as a backup.

*Fallback:* if the link fails, go to https://www.neuronpedia.org/gemma-2-2b/graph and pick "gemma-fact-dallas-austin"
from the **Select Graph** dropdown (Featured tab).

---

## Part B: Practice the steering (20 min)

This is the "turn Texas off, California on → Sacramento" moment.

1. Stay on the Dallas graph with Texas pinned.
2. Click **Steer** in the subgraph panel.
3. A steering panel opens. For the **Texas** feature(s), set the strength to **negative** to turn them off.
   Start at about **−2×**, or 0 if the panel only allows absolute values.
4. Run the steer and see what the model now predicts.
   - If "Austin" drops and another capital rises, that already works as a demo.
5. **Add California.** First find a California feature:
   - In a new tab, open the Dallas graph and click **Remix**.
   - Change "Dallas" to **"Oakland"**, generate, and find the **California** feature the same way you found Texas.
   - Note its feature ID (shown when you click it), then go back to the steering panel on the Dallas graph and add it
     with a **positive** strength.
6. Try strengths until the output flips to **" Sacramento"**. **Write down the exact settings that work.** You'll
   say them out loud during the talk.
7. Screenshot the steered result.

*Fallback:* if you can't add California, just show that **turning Texas off moves the answer away from Austin**.
This is the paper's first intervention. Adjust the slide 7 line in the speaker notes to match.

---

## Part C: The cross-layer version of the same graph (10 min)

1. Open: https://www.neuronpedia.org/gemma-2-2b/graph?sourceSet=clt-hp&slug=clt-hp-the-capital-of-201020250035-20251020-003525
   This is the same Dallas prompt traced with a **cross-layer transcoder (CLT)**, the kind the paper uses. Part A used
   per-layer transcoders.
2. Click the **" Austin"** output again and answer two questions:
   - Is there still a **Texas** feature in the middle?
   - Is there a strong **direct** edge from early Dallas features to "say Austin" that skips Texas?
3. Write down the replacement and completeness scores, bookmark the page and take a screenshot.

Either answer is useful. "Texas is still there" means the real CLT kept the intermediate step here. "The direct
edge dominates" matches the toy experiment. Say whichever one you saw on slide 14.

---

## Part D: The case audit (60 min)

Fill in one row of `case_audit.csv` per prompt. The prompts are already in the file.

**For each row:**

1. Open the Dallas graph from Part A and click **Remix**. Or go to https://www.neuronpedia.org/gemma-2-2b/graph and
   click **+ New Graph**.
2. Paste the row's **prompt** exactly, quote marks included.
3. Pick the transcoder in the row's `transcoder` column:
   - **PLT** = the default "GEMMASCOPE-TRANSCODER-16K".
   - **CLT** = the cross-layer option (the `clt-hp` source set). It may be under **Select Source Set** or
     **Advanced**.
4. Click **Generate Graph**. Note roughly how many seconds it took; this tells you whether a live remix is safe.
5. Fill in the columns:
   - `top_token`, `top_prob`: the model's top next-token guess and its probability, from the output nodes on the right.
   - `replacement_score`, `completeness_score`: from the bottom of the subgraph panel. Pin the top output node first
     if they're blank.
   - `clear_story_in_10min`: **yes** or **no**. Set a 10-minute timer. Can you trace a sensible chain from the input
     words to the answer, like Dallas → Texas → Austin?
   - `steering_confirmed`: **yes**, **no** or **not tried**. Only try it on rows where you found a story.
   - `notes`: one line, e.g. "error nodes dominate", "no Idaho feature", "answered Boise correctly".
   - `graph_url`: paste the page URL.
6. Move on when the timer ends. Running out of time is a result too; write "no".

**Time-saving tip:** do the rows with a filled-in `transcoder` first. If you run short on time, skip the second
arithmetic row and the Michael Jordan row.

---

## Part E: Backup recording (10 min)

1. Press **Cmd+Shift+5**, choose **Record Selected Portion**, and record yourself doing Parts A and B once (open
   graph → click Austin → show Texas → steer → Sacramento).
2. Save the video to your Desktop. If the wifi or Neuronpedia fails during the talk, play it instead.

---

## Part F: Send me the results

Paste back to me:

1. The filled-in `case_audit.csv`, or just say it's saved.
2. The **steering settings** that worked in Part B.
3. Your **bookmarked Dallas graph URL** from Part A.
4. One sentence on what you saw in **Part C** (Texas still there, or a direct edge?).

I'll then fill in slide 14's table and hit rate, slide 16's "[fill in]", the slide 7 link and their speaker notes.
