# Metric definitions

How every number on the pages is computed. "llms lines" refer to the official description at
https://affine.io/public/llms.txt (line numbers as of late 2026; the file changes over time).

Notation: D = the round's gate draw (draw positions that are not anchors and have an outcome for the model),
w = `draw.weights`. "Head" = the defending model of the round (`null_outcomes`, two samples). Estimator (same as the
validator, llms lines 1040-1046): d_t = lora_pass_t - mean(head samples pass_t); delta = sum(w d)/sum(w);
se = sqrt(n/(n-1) * sum((w (d - delta))^2)) / sum(w); z = delta/se. Restricting to a subset uses the same
formulas over that subset.

- **Same-model gap**: the estimator with head sample 0 as the "LoRA" and head sample 1 as the single reference.
- **Like-for-like pass rate**: fix the core set = questions in the active pool of every round of the window
  that has a pool; per round, weighted head pass rate over D ∩ core (both samples). "Never trained" variant
  drops any question that a merged (paid) crown trained on before that round.
- **Luck crown chance** (`noise_crown_prob`): the chance that one entry clears a bar b by luck alone, when it is no
  better than the defending model, is the upper tail of the standard normal at b, L(b) = 0.5 erfc(b / sqrt 2) (6.68% at
  1.5, 30.85% at 0.5; `ZEra.luck_share`). A round with k scored entries and crown bar b has 1 - (1 - L(b))^k. This
  treats the entries as independent; they are all compared with the same samples of the defending model, so their z
  values move together and the true chance is lower: it is an upper bound. An era is a run of rounds with the same
  crown bar; its `crowns_expected_from_noise` is the sum over its rounds. The observed share of the era's scored
  entries above the bar (`share_above_bar`) is reported beside it and never used as the luck rate, so the yardstick
  does not follow the count it is compared with. Luck for a retest is L(`meta.retest_bar`), the validator's `z_bar`
  from the latest round's parameter snapshot (else `config.RETEST_BAR`).
- **Outside benchmarks** (`core.benchmarks`): the benchmarks with `enabled` and `in_avg`. A model (the launch model,
  or a merged model, placed at its crown round) is listed only with a `complete` result for every one of them (the
  latest complete run of each). score = mean of the scores; se = sqrt(sum of se^2) / count; run_at = the latest of
  those runs. Every merged model in the file is listed, not only the window's.
- **Change events** (`core.events`): `at` is when it happened: the close of its round (a retest result: the close of
  the round that ran the retest), a pull request's merge time; the build that first saw it when the data do not say
  (a change of the removed-as-broken list, a round not in the build). `seen_at` is the build that first saw it; "new
  since your last visit" compares `seen_at`. Newest first by `at`, then by kind. Records stored before `seen_at`
  existed are migrated on load (`seen_at` = old `at`, `at` re-stamped where the data say).
- **Earlier solve rate** of question t before round r: head passes / head rollouts over rounds < r in the
  window (from `null_outcomes`, both samples, anchors included); if fewer than 2 rollouts, predicted pass from
  round r's IRT snapshot; else `prior_p`; else missing.
- **Test overlap**: trained question ids ∩ D of the crown round. Expected = sum of pi_t over trained ids in
  that round's IRT snapshot; p-value = Poisson-binomial upper tail (observed or more).
- **Retest overlap**: trained ids ∩ D of the next round that carries a `confirmation` for this crown.
  `excluded_reported` = that round's `confirmation.excluded_training_prompts`. `excluded_replayed` = number of
  trained prompts that map through the base catalog only (`dapo:`/`math:` ids), which is what the validator
  does today (`assembly.py:221` passes the base catalog as `prompt_pool`).
- **Key exposure**: share of D whose answer key was available in the training file: the question is one of
  the file's prompts with a reward-1 rollout or an SFT trace, or its problem text is reproduced in a training
  target (at least half of its word 10-grams, recite.py tokeniser, found in targets; for problems shorter than
  12 words, the whole word sequence contiguous in a target).
- **Copied pool text** (official): `recite.measure_rows` over (prompt, target) rows with a `PoolIndex` of that
  round's active pool (problem + "\n" + answer). `recite_share_incl_own`: the same without the own-prompt
  exclusion.
- **Other questions' keys cited**: training rows whose target contains a word 5-gram that occurs in exactly one
  other active question, with that question's key string (3+ characters, not a bare 1-2 digit number) within
  400 characters after it.
- **Pool coverage**: distinct pool questions among the file's prompts / active pool size.
- **Gain on trained vs untrained**: the estimator for the winner over D ∩ trained and D \ trained.
- **Gain by group / band / status**: the estimator over D split by source group; by predicted pass band
  (hard < 0.2, middle, easy > 0.8); by known-broken (withdrawn at any time, or audit verdict not OK) vs sound.
- **Broken share of the test**: sum over groups of (audit broken rate of the group) x (share of D in the
  group), Wilson interval propagated per group. Only rounds that were sampled by the audit are "measured";
  the rest is the same audit rate applied to that round's mix and must be labelled as an estimate.
- **Pass needs review**: reward 1 and normalised extracted answer != normalised key. Normalisation: strip
  `\boxed{}`, `$`, whitespace, `\left`/`\right`, `\dfrac`/`\tfrac` -> `\frac`, `\text{x}` -> x, `\(` `\)`,
  trailing period, degree marks, lower-case. **Fail looks
  right**: reward 0, not capped, normalised answer == key.
- **Guessing** (`affinewatch/guess.py`): the old guess phrase (`guess.OLD`) is kept as `guess_old` and split in two. An **answer guess** (`guess_answer`; row flag
  `answer_guess`) is a text that guesses its final answer because the question cannot be solved as given: a phrase
  of `guess.STRICT_GUESS` or `guess.STRICT_MUST` (hand-read: 34 of 40 such matches are real answer guesses). A
  **trial step** (`guess_trial`; `trial_step`) is a text the old rule matches that does not guess its answer
  ("let's guess x = 2 and check"). Each strict match is a candidate in `derived/guess_candidates.jsonl`
  (`GuessCandidate`); the judges' classifier writes its verdicts to `derived/judge_guess.json` (`GuessVerdicts`),
  and a verdict decides only once that file is marked `validated` (its first run rejected half of a hand-labelled
  set of clear answer guesses); until then the phrase rule alone counts. Training rows are read from the cached
  crowned files; test answers from their full texts, once per round into `derived/guess/`, so only rounds whose
  texts were kept have the split flags (`RoundIndex.guess_read`); older rounds keep `guess_old` only and have no
  answer-guess figure. The pages show the answer guess as "guessed the answer" and the trial step in table views
  only; the old rule is shown nowhere. **Figure remark**: regex `FIG` in `affinewatch/metrics_batch.py`.
- **Consensus-wrong**: a question with at least 6 head rollouts in the archive window where one normalised
  answer has a share of at least 0.8 and it is not the key.

- **Head to head** (`affinewatch/headtohead.py`, mirrored in `site/js/roles.js` and held together by
  `tests/data/headtohead_cases.json`): the challenger's result on a question against both answers of the defending
  model, the terms of the estimator above. Gained (+1: the defending model failed twice, the challenger passed), lost
  (−1), both passed (0), both failed (0), split passed (+½) and split failed (−½), where the defending model passed
  one of its two answers. The points of a class are sum(w × term) over the class / sum(w) over the scored questions,
  so the six classes add up to the published gain.
- **What an identical model shows** (`headtohead.expected_identical`, `RoundIndex.identical`): each scored
  question's classes are set against one more answer from the defending model, estimated from its earlier record of k
  passes in n answers with the unbiased k/n, k(k−1)/(n(n−1)) and k(k−1)(k−2)/(n(n−1)(n−2)) for p, p² and p³ (gained
  p − 2p² + p³, lost −(p² − p³), split passed +(p² − p³), split failed −(p − 2p² + p³)); a question with fewer than 3
  earlier answers counts as the weighted mean of the others, and a round where fewer than half have 3 gets none
  (rounds 132 to 140). The classes are read only as the excess over this yardstick: on the window, entries that gained
  within half a point show −1.29 points on gained + lost against −1.21 from the yardstick (48 entries), and over 173
  entries the excess of the clear classes is +0.07 + 0.63 × gain.
- **Gain per round** (`dist/data/gain_rounds.json`, `GainRounds`, made at every build from the digests): per round,
  the default challenger's (the winner's, else the best entry's) counts, points, yardstick, gain and published
  standard error, the crown bar, the easy-check result, every scored entry's gain, and its groups. A group carries
  net points (sum(w × term) over the group / sum(w) over all scored questions, with the estimator's standard error
  scaled the same way) only when nothing in its definition depends on the round's answers: the winner's training
  file, questions removed as broken since, source, topic. Groups the answers define carry counts only: an answer ran
  out of length, differs from the key in form, an answer that guesses its final answer (only in rounds whose
  answers' full texts were read), the model disagreeing with the key, and both judges' rulings on such questions.
- **Trained before** (`RvQuestion.trained_before`, a `TrainedBucket` list on every challenger of a round index, the
  default challenger's in `gain_rounds.json`): a test question's exposure in round N is the number of crowned files
  folded into the model defending round N that trained on it. The lineage is the ancestry of the round's
  `head_version_id` in the head chain, which agrees with the rule the round files state (merged at once up to round
  173, after a passed retest from 175, round 163 reverted by hand). Only crowned files of the window count: the
  lineage also holds crowns merged before round 132 whose files are not cached, so training before the window
  counts as none. The challenger's own file is kept apart from the buckets (0, 1, 2, 3 or more). Each bucket gives
  the defending model's and the challenger's pass rate (the mean of per-question pass shares, with a range from
  their spread across questions), the challenger's gain on those questions alone with the validator's standard
  error, and a control: the defending model's record on the same questions before any of those files trained on
  them (for a question never trained on, all its earlier rounds). The buckets' gains, each weighted by its share of
  the draw weights, add up to the published gain.
  Every bucket and cell also carries the lift with its paired shares (`Paired`: the defending model's mean pass share
  before and now over exactly the questions that have both, so now − before is the lift, and the challenger's share
  on the same questions); the never-trained bucket states `first_met`, the questions the defending model had never
  answered before, which are left out of the paired numbers (they pass at about 95% and would otherwise make
  never-trained questions look easier than trained ones). Each challenger has a bucket of every question trained on
  at least once (`trained_any`, times −3, its own file left out), whose gain, with the never-trained bucket's and
  the own file's points, adds up to the published gain; `GainRounds.trained_times` pools the buckets by times alone
  (0, 1, 2, 3 and −3) with the clustered ranges of the pooled grid.
- **When last trained** (`RvQuestion.trained_last`; a `TrainedCell` grid, `trained_grid`, on every challenger of a
  round index beside its buckets, the default challenger's in `gain_rounds.json`): a trained question's recency in
  round N counts round numbers since the crown round of the latest lineage file that trained on it, not crowned
  rounds: recent 1 to 5, mid 6 to 20, old 21 or more, never when no window file trained on it. The challenger's own
  file is a column of its own, at the question's earlier count. A cell carries a bucket's fields and the lift: the
  defending model now minus its own control, the mean over the questions that have both of the per-question
  difference of pass shares, with the standard error of their spread. The page shows the lift as given, not the
  difference of the two rates, which cover different questions. A row of the grid adds up to its bucket plus the
  row's file cell.
- **Pooled grid** (`GainRounds.trained_pooled`; by recency alone, over every count of one or more,
  `trained_recency`, times −2): the default challengers' cells over every round of the gain file. n counts
  question-rounds; rates and lift are means over question-rounds, the gain the rounds' gains weighted by the cell's
  questions. Every range and standard error is clustered by round and by question, because a round shares one
  defending model and one challenger and the same question returns in many rounds; with no question returning, this
  is the spread across rounds. On the window the lift is +4.8 points 1 to 5 rounds after the last training, +3.8
  after 6 to 20 and +4.2 after 21 or more (95% ranges of about ±1.5 to ±2), −0.2 on questions never trained on, and
  +0.8 (±1.8) on the challenger's own file, which the defending model never trained on.
  The same three pooled tables are also written for the range presets of the Progress page
  (`GainRounds.trained_by_range`, keyed by the range's spec: `last10`, `last30`, `163-`, `175-`, `all`; each with
  `first`, `last` and `rounds`), by the same function over only the rounds of the range; `all` equals the
  top-level tables. A range chooses which rounds' question-rounds are pooled and never cuts a question's history:
  times trained, when last trained and the record before the first training come from every earlier round. A
  pooled cell whose question-rounds come from fewer than 3 rounds keeps its values and has no range.
- **First-time passes** (`affinewatch/firstpass.py`): a scored question of round N is in the never-passed set when the
  window's earlier rounds hold at least 16 attempts at it and no pass (`first.min16`, the reading the pages lead
  with; `first.min4` asks for 4 attempts and `first.any` for 1; each side carries its `min_attempts`). Attempts are
  every recorded answer of the defending model, the retest model and every entry: P, F and C count, while E, `-` or a
  missing letter do not, and every answer of an entry that could have learnt the key is left out (drift above the
  cap, or a crowned file over the alarm line for answer keys or copied text). Each round counts the set's questions
  passed by the defending model, the challenger, each entry and any trusted model, each with its denominator
  (`GainRound.first`), beside what a model no better than the defending one passes by luck: per answer
  Beta(c·m, c·(1−m) + t), with m = sigmoid(α + β·logit p_IRT), t the failed attempts, and the prior fitted on
  earlier rounds only; over rounds 136 to 186 this was within 4% of the defending model's own first-time passes,
  where the IRT prediction alone expected 57% too many. A first-time pass **held** when the defending model passes
  the question at least once the next time it answers it (rounds where its letters are only errors are skipped), did
  not hold when it fails it then, and is undecided until then (`first_held`, `first_once`, of which `first_unseen`).
  The running lines count what luck alone gives: for every round a question spends in the set, the chance that at
  least one of its trusted answers passes (`cum_expected` ± `cum_expected_se`), and the chance of a first pass that
  also holds, added in the round the next answer comes (`cum_expected_held`); `cum_first` and `cum_held` are what
  happened, the held count only as far as it was decided by that round. Luck is fitted on the defending model's own
  answers, so its line is fair for that model (27 first-time passes against 28.6 ± 4.8 at 16 attempts) and reads
  every other model as one exactly as good. Per question the round index carries `tried_before`, `passed_before`
  and, for a never-passed question, `p_first` (luck's chance per answer), and the question card `tried_all`,
  `passed_all` and `first_pass` (the round and the model of its first pass after at least one failed attempt,
  whether it `held`, and the `next_round` that decided it).
- **Round index** (`derived/roundview/`, `dist/data/rv/`, `RoundIndex`): every question of the round's test and of
  the winner's training file, with its weight, source, key, the defending model's two results and final answers, each
  kept challenger's, the training rows of the question, and the defending model's record in earlier rounds
  (`before`). Fields at their default are left out of the file. `dist/data/questions_now.json` carries what changes
  after a round has closed: the removed-as-broken list as it stands and the topic tags.
- **Key reach** (`affinewatch/keyreach.py`): for a question where the model's answers agree with each other against
  the key, whether any trusted model's answer passed it in the rounds that drew it, counted by role (the defending
  model, the model of a retest, a crowned entry, another entry). An entry is not trusted when its drift is over the
  cap or its crowned file is over the key-exposure or copied-text alarm. `Core.question_states` gives the state of
  every question the judges' data names as of the build (in use, withdrawn, retired).
- **Retest sides** (`store.retest_sides`): a round that retests the previous crown holds the defending model's
  samples in `null_outcomes` and the other model's in `parent_outcomes`. When the round's `head_version_id` equals
  `confirmation.parent_version_id`, the crown is not merged yet (merge only after a passed retest, retests from
  round 176 on), so `parent_outcomes` is the new model and `null_outcomes` the old one; otherwise (crown merged when
  it won, retests up to round 174) it is the other way round. The estimator with d_t = the new model's mean pass
  minus the old model's reproduces `confirmation.delta` and `se` exactly for every retest from round 133 to 184
  (round 164 has no strings). `confirmation.merged` cannot tell the two rules apart.
- **Each benchmark on its own** (`core.benchmarks.series`): every benchmark of the file over the merged models with
  a complete result on it, from the same runs as the average, with the launch model and the outside reference model;
  the six of the average first.
- **Crowned files against their tests** (`core.file_mix`, oldest round first): one row per crowned round with an
  analysed training file, with the crowned miner's `uid` and two sides, counted on the sets the judges' topic mix
  counts (`core.judge.topics.rounds[].train` and `test`). `file` is the distinct catalog questions of the crowned
  training file (read from the round index, or from the training file when the round has no index); `test` is the
  gate draw positions of that round's test, without the easy checks. Each side gives `n`; `tagged`, the questions
  with a difficulty tag from the classifier; `difficulty`, counts of school, competition, olympiad and advanced over
  the tagged ones; and `broken`, how many are on the removed-as-broken list as it stands at the build (not the batch
  summary's `broken_trained`, which also counts questions that failed the hand audit). Nearly every question on that
  list is miner-submitted, so the page compares the since-removed share among miner-submitted questions.
  Each row also carries the difficulty of what the file trains on (`bands`, `FileBands`): its training rows, and its
  questions counted once, by the defending model's pass rate on the question before the round (`before`, the round
  page's "Correct before"; bands of 20 points with the lower edge inclusive and 100% in the top band; "none" when
  the model had no earlier answer), with the mean over rows that have a history, and the same bands over that
  round's scored test questions (`test_bands`, `test_mean`). A crown's dominant band is the one with the most rows;
  a tie goes to the band of the mean.
  The standard deviations of the pass rate before (`bands.sd_rows`, `bands.sd_questions`, `test_sd`; population
  form) describe the spread of difficulty within a file and within its test. Each row also carries, per band, the
  validator's estimator on that round's scored test questions in the band with the crowned file's own questions left
  out (`n`, `gain`, `se`, and both sides' weighted pass shares): `band_gain` at the crowning round (the winner
  against the defending model) and `band_gain_retest` at `retest_round` (the new model against the old one, sides
  from `store.retest_sides`). The bands come from earlier rounds only, so both models face the same fresh draw; the
  crowning-round gain is inflated by selection, since a crown is the entry that scored highest, while the retest's
  is not; the band parts together with the left-out questions add up exactly to the published gains.
- **Training limits and update totals** (`core.limits`, `TrainLimits`; `Recipe.updates_*`): the limits are read
  from the latest round's published parameters (`store.params_snapshot`): the behaviour-drift cap (`max_kl_tok`),
  the training window (`train_time_budget_s`), the most stages (`max_stages`), the upper bounds of passes and of
  updates per pass a stage may ask for (`recipe.miner_bounds`: `steps`, `minibatches`) and the cost cap in
  token-steps (`max_train_token_steps`). `cost_questions` says what the cost cap allows at one pass:
  cap // (answers × (prompt tokens + the answer's tokens as far as the context leaves room + 1)), with 2 answers per
  question, the answer length the median over the latest 5 transcript rounds of the defending model's median
  answer length, and the prompt a typical test question with its instruction, estimated at 4 characters a token
  (about 1% of the cost); at k passes the cap allows 1/k of it. A crowned file's weight updates are, per stage,
  passes × updates per pass (an unset one at its published default), summed by the stage's kind
  (`metrics_batch.with_updates`): imitation (SFT), reinforcement (GRPO) or mixed. `core.limits` is None when the
  parameters are not cached.
- **Removals by day** (`core.removals`): the removed-as-broken list by the day its questions were added, oldest
  first, made at build time from the cached list (`store.withdrawn()`, each row's `added_at`) and the judges'
  summary. Each row gives `date`, `removed`, `by_reason` (in the plain words of `questions_now.json`'s `broken`) and
  `by_source`, then how many of the day's questions the judges had ruled on before that UTC day. `flagged`: both
  judges found the key wrong or the question unclear (`roundview.judged_keys`, the rule of the page's key checks).
  `flagged_one`: at least one judge flagged it (any ruling that is not "key right"; includes `flagged`).
  `flagged_same_day`: both judges, on the removal day itself (order within the day unknown). `ruled_fine`: the
  judges had passed it and never flagged it before that day; a pass is the first judge's alone, since the second is
  asked only about a flag. The rulings are the summary's suspect keys (those routed from failure readings
  included), its rolling-audit window and every agreed fault ruling of the audit from all its days
  (`build.judge_rulings`); a suspect ruling that later drops out of the summary no longer counts.
  `ruled_fine` is never a problem state: no reading or event uses it.
- **Broken questions reading** (`tripwires.broken_reading`, mirrored by `brokenReading` in `site/js/readings.js`):
  the judges' rolling audit once it has 30 rulings, else the one-off audit's overall rate. Watch above 5%, alarm
  above 10% when no clean-up removed broken questions in the last 10 rounds. It has no history: a change of the rule
  makes no event.
