import { test } from "node:test";
import assert from "node:assert/strict";
import {
  identity,
  transpose,
  add,
  multiply,
  matVec,
  determinant,
  solve,
  inverse,
  trace,
  equals,
} from "../src/index.js";

test("identity", () => {
  assert.deepEqual(identity(3), [
    [1, 0, 0],
    [0, 1, 0],
    [0, 0, 1],
  ]);
});

test("transpose", () => {
  assert.deepEqual(
    transpose([
      [1, 2, 3],
      [4, 5, 6],
    ]),
    [
      [1, 4],
      [2, 5],
      [3, 6],
    ]
  );
});

test("add", () => {
  assert.deepEqual(add([[1, 2]], [[3, 4]]), [[4, 6]]);
});

test("multiply", () => {
  const a = [
    [1, 2],
    [3, 4],
  ];
  const b = [
    [5, 6],
    [7, 8],
  ];
  assert.deepEqual(multiply(a, b), [
    [19, 22],
    [43, 50],
  ]);
});

test("multiply respects inner dimension", () => {
  assert.throws(() => multiply([[1, 2, 3]], [[1, 2]]), /inner dimensions/);
});

test("matrix-vector product", () => {
  assert.deepEqual(
    matVec(
      [
        [1, 0, 2],
        [0, 3, 0],
      ],
      [4, 5, 6]
    ),
    [16, 15]
  );
});

test("determinant 2x2 and 3x3", () => {
  assert.equal(
    determinant([
      [1, 2],
      [3, 4],
    ]),
    -2
  );
  const d = determinant([
    [6, 1, 1],
    [4, -2, 5],
    [2, 8, 7],
  ]);
  assert.ok(Math.abs(d - -306) < 1e-9);
});

test("determinant of a singular matrix is zero", () => {
  assert.equal(
    determinant([
      [1, 2],
      [2, 4],
    ]),
    0
  );
});

test("solve a linear system", () => {
  // 2x + y = 5 ; x + 3y = 10  ->  x = 1, y = 3
  const x = solve(
    [
      [2, 1],
      [1, 3],
    ],
    [5, 10]
  );
  assert.ok(Math.abs(x[0] - 1) < 1e-9);
  assert.ok(Math.abs(x[1] - 3) < 1e-9);
});

test("inverse times original is identity", () => {
  const a = [
    [4, 7],
    [2, 6],
  ];
  const inv = inverse(a);
  // known closed form: 1/10 * [[6,-7],[-2,4]]
  assert.ok(equals(inv, [
    [0.6, -0.7],
    [-0.2, 0.4],
  ]));
  assert.ok(equals(multiply(a, inv), identity(2)));
});

test("inverse of a 3x3 round-trips", () => {
  const a = [
    [1, 2, 3],
    [0, 1, 4],
    [5, 6, 0],
  ];
  assert.ok(equals(multiply(a, inverse(a)), identity(3)));
});

test("trace", () => {
  assert.equal(
    trace([
      [1, 9],
      [9, 5],
    ]),
    6
  );
});

test("singular matrix has no inverse", () => {
  assert.throws(() =>
    inverse([
      [1, 2],
      [2, 4],
    ])
  );
});
