/*
 * CBMC Bounded Model Checking of AdaptiveDegrader (extension/src/content/session.ts lines 194-279).
 *
 * Verifies with symbolic non-deterministic inputs over bounded traces:
 *   1. INV-A1: level is always in {0, 1, 2}.
 *   2. INV-A2: When hasDebanding is false, level can NEVER be 1.
 *   3. INV-A3: cooldownMs is always strictly bounded in [15000, 120000] and never overflows.
 *   4. INV-A4: Step-down recovery NEVER occurs before cooldownMs elapsed or before 16 clean frames.
 *   5. INV-A5: Liveness — from any degraded state, once cooldown elapses and 16 consecutive clean
 *      outcomes arrive, level MUST strictly decrease.
 */
#include <assert.h>
#include <stdbool.h>
#include <stdint.h>

#define DEGRADE_WINDOW_SIZE 16
#define DEGRADE_RING_DROP_THRESHOLD 2
#define DEGRADE_MISSED_MIDPOINT_THRESHOLD 3
#define DEGRADE_QUEUE_LATENCY_THRESHOLD 4
#define DEGRADE_BASE_COOLDOWN_MS 15000LL
#define DEGRADE_MAX_COOLDOWN_MS 120000LL
#define DEGRADE_RECUR_WINDOW_MS 30000LL

bool nondet_bool(void);
int64_t nondet_i64(void);

typedef struct {
  bool ringDrop;
  bool missedMidpoint;
  bool queueOverBudget;
} Outcome;

typedef struct {
  Outcome outcomes[DEGRADE_WINDOW_SIZE];
  int len;
  int currentLevel;
  bool hasChanged;
  int64_t changedAtMs;
  bool hasSteppedUp;
  int64_t steppedUpAtMs;
  int64_t cooldownMs;
} AdaptiveDegrader;

static void degrader_init(AdaptiveDegrader *d) {
  d->len = 0;
  d->currentLevel = 0;
  d->hasChanged = false;
  d->changedAtMs = 0;
  d->hasSteppedUp = false;
  d->steppedUpAtMs = 0;
  d->cooldownMs = DEGRADE_BASE_COOLDOWN_MS;
}

static int degrader_record(AdaptiveDegrader *d, int64_t nowMs, Outcome o, bool hasDebanding) {
  if (d->len < DEGRADE_WINDOW_SIZE) {
    d->outcomes[d->len++] = o;
  } else {
    for (int i = 1; i < DEGRADE_WINDOW_SIZE; i++) d->outcomes[i - 1] = d->outcomes[i];
    d->outcomes[DEGRADE_WINDOW_SIZE - 1] = o;
  }

  int ringDrops = 0, missed = 0, queueOver = 0;
  for (int i = 0; i < d->len; i++) {
    if (d->outcomes[i].ringDrop) ringDrops++;
    if (d->outcomes[i].missedMidpoint) missed++;
    if (d->outcomes[i].queueOverBudget) queueOver++;
  }

  bool overloaded = (ringDrops >= DEGRADE_RING_DROP_THRESHOLD) ||
                    (missed >= DEGRADE_MISSED_MIDPOINT_THRESHOLD) ||
                    (queueOver >= DEGRADE_QUEUE_LATENCY_THRESHOLD);

  if (overloaded) {
    int next = (d->currentLevel == 0) ? (hasDebanding ? 1 : 2) : 2;
    if (next > d->currentLevel) {
      if (d->hasSteppedUp && (nowMs - d->steppedUpAtMs <= DEGRADE_RECUR_WINDOW_MS)) {
        int64_t doubled = d->cooldownMs * 2;
        d->cooldownMs = (doubled < DEGRADE_MAX_COOLDOWN_MS) ? doubled : DEGRADE_MAX_COOLDOWN_MS;
      }
      d->currentLevel = next;
      d->hasChanged = true;
      d->changedAtMs = nowMs;
      d->len = 0;
    }
    return d->currentLevel;
  }

  bool cooldown_ok = !d->hasChanged || (nowMs - d->changedAtMs >= d->cooldownMs);
  if (d->currentLevel > 0 &&
      d->len >= DEGRADE_WINDOW_SIZE &&
      ringDrops == 0 && missed == 0 && queueOver == 0 &&
      cooldown_ok) {
    int prev = d->currentLevel;
    d->currentLevel = (prev == 2 && hasDebanding) ? 1 : 0;
    d->hasChanged = true;
    d->changedAtMs = nowMs;
    d->hasSteppedUp = true;
    d->steppedUpAtMs = nowMs;
    d->len = 0;
  }
  return d->currentLevel;
}

int main(void) {
  /* Part 1: Symbolic safety check over arbitrary monotonic timestamps & outcomes */
  AdaptiveDegrader d;
  degrader_init(&d);

  bool hasDebanding = nondet_bool();
  int64_t nowMs = 0;

  for (int step = 0; step < 22; step++) {
    int64_t dt = nondet_i64();
    __CPROVER_assume(dt >= 0 && dt <= 60000);
    nowMs += dt;

    int prevLevel = d.currentLevel;
    int prevLen = d.len;
    bool prevHasChanged = d.hasChanged;
    int64_t prevChangedAt = d.changedAtMs;
    int64_t prevCooldown = d.cooldownMs;

    Outcome o = { nondet_bool(), nondet_bool(), nondet_bool() };
    int lvl = degrader_record(&d, nowMs, o, hasDebanding);

    /* INV-A1: valid level */
    assert(lvl == 0 || lvl == 1 || lvl == 2);

    /* INV-A2: Level 1 never entered when debanding is off */
    if (!hasDebanding) assert(lvl != 1);

    /* INV-A3: cooldown strictly bounded */
    assert(d.cooldownMs >= DEGRADE_BASE_COOLDOWN_MS && d.cooldownMs <= DEGRADE_MAX_COOLDOWN_MS);

    /* INV-A4: recovery never happens early */
    if (lvl < prevLevel) {
      assert(!prevHasChanged || (nowMs - prevChangedAt >= prevCooldown));
      assert(prevLen >= DEGRADE_WINDOW_SIZE - 1);
      assert(!o.ringDrop && !o.missedMidpoint && !o.queueOverBudget);
    }
  }

  /* Part 2: Liveness check — from any degraded state, cooldown + 16 clean frames MUST step down */
  AdaptiveDegrader d2;
  degrader_init(&d2);
  d2.currentLevel = nondet_bool() ? 2 : 1;
  d2.hasChanged = true;
  d2.changedAtMs = 1000;
  int64_t cd = nondet_i64();
  __CPROVER_assume(cd >= DEGRADE_BASE_COOLDOWN_MS && cd <= DEGRADE_MAX_COOLDOWN_MS);
  d2.cooldownMs = cd;
  bool deb2 = nondet_bool();
  int startLevel = d2.currentLevel;

  int64_t t = 1000 + cd;
  Outcome clean = { false, false, false };
  for (int i = 0; i < DEGRADE_WINDOW_SIZE; i++) {
    t += 16;
    degrader_record(&d2, t, clean, deb2);
  }
  assert(d2.currentLevel < startLevel);
  if (startLevel == 2 && deb2) assert(d2.currentLevel == 1);
  if (startLevel == 2 && !deb2) assert(d2.currentLevel == 0);
  if (startLevel == 1) assert(d2.currentLevel == 0);

  return 0;
}
