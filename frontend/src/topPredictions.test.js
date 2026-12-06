import test from "node:test";
import assert from "node:assert/strict";

import { rankTopPredictions } from "./topPredictions.js";

const rows = [
  { class: "MEL", probability: 0.02 },
  { class: "ACK", probability: 0.5 },
  { class: "NEV", probability: 0.1 },
  { class: "BCC", probability: 0.3 },
  { class: "SCC", probability: 0.06 },
  { class: "SEK", probability: 0.02 },
];

test("Top 1, Top 3 and Top 6 render in descending probability order", () => {
  assert.deepEqual(rankTopPredictions(rows, 1).map(({ class: label }) => label), ["ACK"]);
  assert.deepEqual(rankTopPredictions(rows, 3).map(({ class: label }) => label), ["ACK", "BCC", "NEV"]);
  const topSix = rankTopPredictions(rows, 6);
  assert.equal(topSix.length, 6);
  assert.deepEqual(topSix.map(({ class: label }) => label), ["ACK", "BCC", "NEV", "SCC", "MEL", "SEK"]);
  assert.deepEqual(topSix.map(({ probability }) => probability), [...topSix.map(({ probability }) => probability)].sort((a, b) => b - a));
});

test("invalid prediction rows and limits are safely handled", () => {
  assert.deepEqual(rankTopPredictions(null), []);
  assert.deepEqual(rankTopPredictions([{ class: "BCC", probability: Number.NaN }]), []);
  assert.equal(rankTopPredictions(rows, 10).length, 6);
});
