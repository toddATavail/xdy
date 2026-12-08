//! # xDy: Once-and-for-all dice expression compiler
//!
//! `xDy` is an extremely fast dice expression compiler that can be used to
//! generate pseudorandom numbers. It is designed for use within a variety of
//! applications, such as role-playing games (RPGs) and simulations, but also
//! suits other applications that must introduce controlled randomness or
//! generate specific probability distributions. It is written in Rust for
//! maximum performance, safety, and portability.
//!
//! ## Overview
//!
//! `xDy` compiles dice expressions into reusable functions that can be applied
//! to user-supplied pseudorandom number generators (pRNGs) to simulate dice
//! rolls. Functions may define formal parameters or bind values supplied
//! through an environment. A six-pass optimizing compiler produces efficient
//! code for each dice expression, so the resulting functions can be
//! used to generate dice rolls with minimal overhead. The generated code
//! targets a dedicated intermediate representation (IR) that is designed
//! specifically for dice expressions. An efficient evaluator interprets the IR
//! to produce the final result.
//!
//! Beyond generating just a final tally, `xDy` also provides detailed
//! information about the individual dice rolls that contributed to the total.
//! So `3D6 + 1D8` might produce a total of `18`, but it also tells you that
//! the six-sided dice produced [`3`, `5`, `4`] and the eight-sided die
//! produced `6`.
//!
//! `xDy` also provides analytical capabilities. `xDy` can compute the bounds
//! and probability distribution of a dice expression. For example, `xDy` can
//! determine that `3D6 + 1D8` has a minimum value of `4`, has a maximum value
//! of `26`, and puts the probability of rolling a `10` at `0.046875`
//! (`81/1728`).
//! Bounds are computed by interval arithmetic over a static analysis, so a
//! parameter or external variable need not be pinned to a single value: it may
//! be given an interval, or left unsupplied entirely, in which case it is
//! bounded by the whole of `i32` and the answer remains sound. Probability
//! distributions are exact, and computed in one forward pass over the
//! expression, without enumerating its rolls, within a budget that the caller
//! can weigh against an estimate before the pass begins.
//!
//! ## Installation
//!
//! Add `xDy` to your `Cargo.toml`, together with version `0.10` of `rand`,
//! whose [`Rng`](rand::Rng) trait supplies every roll:
//!
//! ```toml
//! [dependencies]
//! xdy = "0.14"
//! rand = "0.10"
//! ```
//!
//! Or run `cargo add xdy rand@0.10`. See [Cargo features](#cargo-features) for
//! the optional features.
//!
//! ## Upgrading from 0.14
//!
//! `0.15.0` adds keep, reroll, and explode clauses, and the greatest and least
//! of expressions, `highest(…)` and `lowest(…)` (see [Language
//! features](#language-features)). It also adds source classification, which
//! tags the tokens of an expression with their semantic roles, for editors and
//! syntax highlighters (see [Classification](#classification)), and guarantees
//! which characters may occur in an expression outside braces, for hosts that
//! embed expressions in text of their own. It makes every message that it may
//! show a person localizable (see [Localization](#localization)). A reroll changes the
//! value of a die after the roll, and an explode adds dice to it, which the
//! counts of the lowest and highest dice dropped, by which a rolling record
//! described its drops, cannot express. So a [`RollingRecord`] now holds its
//! dice in the order rolled, each kept or crossed out. Every expression that
//! `0.14` accepts answers the same totals, bounds, and distributions, but code
//! that reads rolling records, or that matches or visits the IR, the AST, or
//! diagnostics exhaustively, must change. I regret the churn, and hope that the
//! steps below make the move painless:
//!
//! * [`RollingRecord::dice`], a vector of [`Die`]s in the order rolled,
//!   replaces `results`, `lowest_dropped`, and `highest_dropped`. Each [`Die`]
//!   holds its [`value`](Die::value); its [`fate`](Die::fate), which is
//!   [`Fate::Kept`], [`Fate::Dropped`] if a drop or keep crossed it out, or
//!   [`Fate::Rerolled`] if a reroll did; and its [`origin`](Die::origin), which
//!   is [`Origin::Rolled`] if the roll rolled it, [`Origin::Replaces`] with the
//!   index of the die that it replaces if a reroll rolled it,
//!   [`Origin::Extends`] with the index of the die that it extends if an
//!   explode rolled it, or [`Origin::Saturates`] with the index of the die
//!   after which it stands for the endless dice of a saturated chain.
//!   [`Origin::link`] answers the index that any origin but `Rolled` names, and
//!   [`Die::kept`], [`replacing`](Die::replacing),
//!   [`extending`](Die::extending), and [`saturating`](Die::saturating) build
//!   each kind of die. Where you read `record.results`, read
//!   `record.dice.iter().map(|die| die.value)`, but mind that a reroll appends
//!   its replacements, and an explode its extensions, so a record may hold more
//!   dice than its roll did.
//! * [`RollingRecord::dropped`] replaces the methods `lowest_dropped` and
//!   `highest_dropped`, answering every die that a drop or keep crossed out, in
//!   the order rolled. Once keeps and rerolls may come between drops, the dice
//!   crossed out at each end no longer stand apart, so the record no longer
//!   says which end each came from. The new
//!   [`rerolled`](RollingRecord::rerolled) answers the dice that rerolls
//!   crossed out.
//! * [`RollingRecord::kept`] answers the kept results in the order rolled, not
//!   ascending, so sort them if you relied on their order.
//!   [`sum`](RollingRecord::sum) is unchanged for every record that no explode
//!   extended.
//! * The new [`RollingRecord::chains`] answers the chains of a record: for each
//!   die that the roll rolled, the indices of the dice that descend from it by
//!   their links. [`sum`](RollingRecord::sum), and every drop and keep, count
//!   each chain still kept as one die, worth its total, which is the sum of its
//!   kept dice, or the value of its saturated die if it has one, and of chains
//!   of equal totals, compare their dice in ascending order before the order
//!   rolled. So [`kept`](RollingRecord::kept) answers the results of dice, not
//!   the totals of chains, and once an explode saturates a chain, the results
//!   that `kept` answers no longer add up to `sum`: read the total of a record
//!   from `sum`.
//! * A rolling record prints its dice in the order rolled, each crossed-out die
//!   prefixed with `~`, as in `4D6: [5, ~1, 3, 6]`, rather than sorted, with
//!   the dropped dice set apart by semicolons. It prints a saturated die as `∞`
//!   or `-∞`, unless its value is `0`, and prints no links.
//! * With the `serde` feature, a rolling record serializes its `dice`, so a
//!   record serialized by `0.14` does not deserialize.
//! * A drop crosses out the lowest or highest of the dice still kept, and of
//!   equal dice, the first rolled. The new [`RollingRecord::keep_lowest`],
//!   [`keep_highest`](RollingRecord::keep_highest), and
//!   [`reroll`](RollingRecord::reroll) apply keeps and rerolls to a record, as
//!   [`drop_lowest`](RollingRecord::drop_lowest) and
//!   [`drop_highest`](RollingRecord::drop_highest) apply drops.
//! * [`Instruction`] gains [`KeepLowest`], [`KeepHighest`], [`Reroll`], and
//!   [`Min`], and [`InstructionVisitor`] requires
//!   [`visit_keep_lowest`](InstructionVisitor::visit_keep_lowest),
//!   [`visit_keep_highest`](InstructionVisitor::visit_keep_highest),
//!   [`visit_reroll`](InstructionVisitor::visit_reroll), and
//!   [`visit_min`](InstructionVisitor::visit_min). A [`Reroll`] holds a
//!   [`Predicate`] and a [`Limit`], and its predicate resolves to the
//!   [`Criterion`] that [`RollingRecord::reroll`] takes. A [`Min`] answers the
//!   lesser of its operands, as [`Max`] answers the greater. [`AssemblyError`]
//!   gains [`KeepSourceMismatch`](AssemblyError::KeepSourceMismatch) and
//!   [`RerollSourceMismatch`](AssemblyError::RerollSourceMismatch), as it has
//!   [`DropSourceMismatch`](AssemblyError::DropSourceMismatch).
//! * [`Instruction`] gains [`Explode`], and [`InstructionVisitor`] requires
//!   [`visit_explode`](InstructionVisitor::visit_explode). An [`Explode`] holds
//!   a [`Predicate`] and a [`Limit`], as a [`Reroll`] does, and
//!   [`RollingRecord::explode`] applies it to a record, appending dice whose
//!   [`origin`](Die::origin) is [`Origin::Extends`] or [`Origin::Saturates`].
//!   [`AssemblyError`] gains
//!   [`ExplodeSourceMismatch`](AssemblyError::ExplodeSourceMismatch), and
//!   [`BuildError`] gains [`Unbounded`](BuildError::Unbounded), with which the
//!   forward pass refuses a function in which an explode without limit, which
//!   does not match every face, may grow a chain without bound. It builds the
//!   exact distributions of limited explodes, and of unlimited ones that match
//!   every face, and so saturate. The estimate prices every function that the
//!   pass builds: every explode whose chains no later reroll or explode reads,
//!   which reduce to their totals at once, and every explode and reroll of
//!   whole chains, for a later reroll or explode, whether before or after a
//!   drop or keep, on results that a split fixed, or on chains that an explode
//!   without limit saturated, and every split of whole chains. The estimate of
//!   a function that the pass refuses as [`Unbounded`](BuildError::Unbounded)
//!   saturates every quantity, but its [class](Cost::class) still says that it
//!   explodes.
//! * [`ast::DiceExpression`] gains `KeepLowest`, `KeepHighest`, `Reroll`, and
//!   `Explode`, and [`ast::ASTVisitor`] requires
//!   [`visit_keep_lowest`](ast::ASTVisitor::visit_keep_lowest),
//!   [`visit_keep_highest`](ast::ASTVisitor::visit_keep_highest),
//!   [`visit_reroll`](ast::ASTVisitor::visit_reroll), and
//!   [`visit_explode`](ast::ASTVisitor::visit_explode). An [`ast::Explode`]
//!   holds an [`ast::Predicate`] and an [`ast::Limit`], as an [`ast::Reroll`]
//!   does. [`ast::ASTVisitor`] also offers
//!   [`enter_keep_lowest`](ast::ASTVisitor::enter_keep_lowest),
//!   [`enter_keep_highest`](ast::ASTVisitor::enter_keep_highest),
//!   [`enter_reroll`](ast::ASTVisitor::enter_reroll), and
//!   [`enter_explode`](ast::ASTVisitor::enter_explode), which do nothing by
//!   default.
//! * [`s_expr::SExprError`] gains
//!   [`UnknownPredicate`](s_expr::SExprError::UnknownPredicate) and
//!   [`UnknownLimit`](s_expr::SExprError::UnknownLimit), for the predicate or
//!   limit of a `(reroll …)` or an `(explode …)` that opens with an unknown
//!   keyword.
//! * [`ast::Expression`] gains [`Extremum`](ast::Expression::Extremum), whose
//!   [`ast::Extremum`] holds a [`Direction`](ast::Direction), `Highest` or
//!   `Lowest`, and its arguments in the order written. [`ast::ASTVisitor`]
//!   requires [`visit_extremum`](ast::ASTVisitor::visit_extremum), which
//!   receives the outputs of the arguments in order, and offers
//!   [`enter_extremum`](ast::ASTVisitor::enter_extremum), which does nothing by
//!   default.
//! * [`diagnostics::DiagnosticKind`] gains the kinds that diagnose malformed
//!   keep, reroll, and explode clauses, and malformed calls of `highest` and
//!   `lowest`, and [`DanglingSign`](diagnostics::DiagnosticKind::DanglingSign),
//!   which diagnoses a `-` that begins faces or a value of a list but that no
//!   digits follow, as in `4d-` or `3D[1, -]`.
//! * A name may no longer begin with `#`, even after whitespace, so `{#x}` and
//!   `{ #x}` no longer parse: braced text that begins with `#` is reserved for
//!   notation to come. A name may still contain `#`, so rename `{#bonus}` to,
//!   e.g., `{bonus#}`. The doctor diagnoses such text as the new
//!   [`ReservedName`](diagnostics::DiagnosticKind::ReservedName), without a
//!   fix.
//! * [`Class`] gains [`rerolls`](Class::rerolls), which says whether some
//!   reroll may reroll or cross out a die, and [`explodes`](Class::explodes),
//!   which says whether some explode may extend or saturate a chain.
//! * Every message that the crate may show a person is now a
//!   [`Text`](text::Text) of the new [`text`] module, with a stable id, so that
//!   a host may render it in any language (see [Localization](#localization)).
//!   [`Diagnostic::message`](diagnostics::Diagnostic::message),
//!   [`RelatedLabel::message`](diagnostics::RelatedLabel::message),
//!   [`Suggestion::description`](diagnostics::Suggestion::description), and
//!   [`Placeholder::description`](diagnostics::Placeholder::description) are
//!   `Text`s rather than strings, and
//!   [`Placeholder::valid_kinds`](diagnostics::Placeholder::valid_kinds) is a
//!   slice of `Text`s. Each renders the same English as before as its
//!   `Display`, so where you read one as a string, call `to_string()`.
//! * Every error type, and [`diagnostics::DiagnosticKind`], implements
//!   [`Localizable`](text::Localizable), whose text its `Display` renders; the
//!   English is unchanged.
//! * [`NomErrorKind::expectations`](parser::NomErrorKind::expectations) answers
//!   a vector of [`Expectation`](parser::Expectation)s rather than of strings:
//!   a literal token, a literal character, or a named construct, such as an
//!   integer or a dice expression, each of which renders as before.
//! * [`AssemblyError::Syntax`] carries the `combinator` that rejected the input
//!   and the token `near` which it did, in place of a `description` that
//!   rendered both.
//!
//! ## Upgrading from 0.13
//!
//! `0.14.0` replaces histograms with exact probability distributions. Through
//! `0.13.0`, a histogram counted the paths through an expression's rolls, as
//! though every path were equally likely. That holds when the dice are fixed,
//! but not when a roll decides how many dice to roll, how many faces they have,
//! or the bounds of a range: in `(1D3)D3`, the count, `1D3`, decides whether
//! one, two, or three `D3`s follow. Each count is equally likely, but leads to
//! `3`, `9`, or `27` paths, so each path after a count of `1` is three times as
//! likely as each path after a count of `2`, and nine times as likely as each
//! path after a count of `3`. `0.13.0` weighed all `39` paths alike, and so put
//! the probability of a total of `1` at `1/39`, where it is `1/9`.
//! Distributions now weigh every outcome exactly, and a Lean specification,
//! with proofs, an executable Lean oracle, and property tests hold them to the
//! semantics of the language. Beyond that fix:
//!
//! * [`Distribution`] replaces `Histogram`. Its weights are unbounded integers
//!   ([`Weight`]), and it answers exact [`Probability`]s, its [cumulative
//!   distribution](Distribution::cdf) and [quantiles](Distribution::quantile),
//!   and its [mean](Distribution::mean) as a signed [`Rational`].
//! * [`Evaluator::plan_distribution`] replaces the serial and parallel
//!   `HistogramBuilder`s and their `EvaluationStateIterator`s. It answers a
//!   [`DistributionPlan`], whose [`estimate`](DistributionPlan::estimate)
//!   prices the build before it runs, and whose
//!   [`build`](DistributionPlan::build) computes the distribution within a
//!   [`Budget`] of steps and cells, reports its progress, and may be cancelled.
//!   [`BuildError::BudgetExhausted`] replaces
//!   `EvaluationError::HistogramBudgetExhausted`.
//! * [`Evaluator::sample`] estimates a distribution by sampling, for when the
//!   exact one costs too much.
//! * The `parallel-histogram` feature, and with it the dependency on `rayon`,
//!   is gone: the forward pass that computes distributions is serial, and far
//!   faster than the parallel builder was (see [Performance](#performance)).
//! * [`Validator`] takes two lifetimes, as `Validator<'a, 'src>`, and is no
//!   longer `Copy`, since driving it as an [`ASTVisitor`](ast::ASTVisitor) now
//!   performs every check.
//! * The parser combinator [`constant`](parser::constant) reads only an
//!   unsigned constant, as the grammar's `CONSTANT` does, and the new
//!   [`integer`](parser::integer) reads a signed one, as the grammar's
//!   `INTEGER` does.
//! * `tree-sitter-xdy` names every face of a die `integer`, and every other
//!   literal `constant`; `negative_constant` is gone.
//!
//! ## Language features
//!
//! `xDy` aims to achieve sufficient expressiveness to cover the gamut of use
//! cases established by popular RPG systems. The following features are
//! supported:
//!
//! * Constants: `-1`, `0`, `1`, `2`, `3`, …
//! * Standard dice, `xDy`, where the count `x` and the faces `y` are each a
//!   constant, a name, a binding, or a group: `1D6`, `2D8`, `3D10`, `4D17`,
//!   `{x}D{y}`, `(1D4)D6`, …
//! * Custom dice, e.g., Fudge dice: `1D[-1, 0, 1]`, `2D[-1, 0, 1, 3, 5]`,
//!   `3D[1, 1, 2, 3, 5, 8]`, …
//! * Arithmetic
//!   * Negation: `-1`, `-1D4`, …
//!   * Addition: `1 + 1`, `1 + 1D4`, `1D6 + 1D8`, …
//!   * Subtraction: `3 - 2`, `1 - 1D4`, `1D6 - 1D8`, …
//!   * Multiplication: `2 * 3`, `2 × 3`, `2 * 1D4`, `2D6 * 1D8`, …
//!   * Division: `6 / 2`, `6 ÷ 2`, `6 / 1D4`, `1D6 / 1D8`, …
//!   * Modulus: `6 % 2`, `6 % 1D4`, `1D6 % 1D8`, …
//!   * Exponentiation: `2 ^ 3`, `2 ^ 1D4`, `2D6 ^ 1D8`, …
//! * Grouping: `(1 + 2) * 3`, `1 + (2 * 3D4)`, `(3 * 2)D5`, `4D(5 - 2)`, …
//! * Ranges, i.e., a single value chosen uniformly between two bounds,
//!   inclusive: `[1:6]`, `[3:18]`, `[{x}:2 * {x}]`, …
//! * Greatest and least of two or more expressions: `highest(1D20, 1D20)`,
//!   `highest(1D6 - 2, 1)`, `lowest({POW} * 5, 99)`, `lowest(highest(1D4, 1D6),
//!   1D8)`, …
//! * Drop lowest: `4D6 drop lowest`, `4D6 drop lowest 1`, `2D8 drop lowest 2`,
//!   …
//! * Drop highest: `4D6 drop highest`, `4D6 drop highest 1`, `2D8 drop highest
//!   2`, …
//! * Keep lowest: `4D6 keep lowest`, `4D6 keep lowest 3`, `2D20 keep lowest`, …
//! * Keep highest: `4D6 keep highest 3`, `2D20 keep highest`, `5D10 keep
//!   highest {k}`, …
//! * Reroll, once, a given number of times, or without limit: `1D6 reroll = 1`,
//!   `2D8 reroll ≥ 5`, `2D8 reroll >= 5 1 time`, `2D8 reroll ≤ 2 3 times`,
//!   `{n}: 3D6 reroll = 1 {n} times`, `1D6 reroll = 1 unlimited times`, `1D6
//!   reroll < 3 ∞ times`, …
//! * Explode, once, a given number of times, or without limit: `1D6 explode =
//!   6`, `2D8 explode ≥ 7`, `2D8 explode >= 7 1 time`, `1D6 explode = 6 2
//!   times`, `{n}: 3D6 explode = 6 {n} times`, `1D10 explode in 9..=10
//!   unlimited times`, `1D6 explode = 6 ∞ times`, …
//! * Reroll and explode predicates:
//!   * Comparisons with a threshold: `= 1`, `≠ 3` or `!= 3`, `< 3`, `≤ 2` or
//!     `<= 2`, `> 5`, `≥ 5` or `>= 5`, `< {dc}`, `= (1D6)`, …
//!   * Lists of integers: `in [1, 2]`, `in [-1]`, `in []`, …
//!   * Ranges, half-open or inclusive: `in 1..3`, `in 1..=3`, `in -1..=1`, `in
//!     1..={x}`, `in (1D4)..=6`, …
//! * Chained drops, keeps, rerolls, and explodes, applied in the order written:
//!   `4D6 drop lowest drop highest`, `4D6 drop lowest keep lowest 2`, `5D6 keep
//!   highest 3 drop lowest`, `4D6 drop lowest reroll = 1`, `4D6 reroll = 1 drop
//!   lowest`, `5D10 explode = 10 keep highest 3`, `5D10 keep highest 3 explode
//!   = 10`, `1D6 explode = 6 reroll = 1`, …
//! * Formal parameters: `{x}: 1D6 + {x}`, `{y}: 1D6 + {y}`, `{x}, {y}:
//!   {x}D{y}`, …
//! * Environmental variables: `1D6 + {x}`, `1D6 + {y}`, `{x}D{y}`, …
//! * Subexpression naming: `{x}@(3D6) + {x}`, `{y}: {x}@(3D6) + {x} + {y}`,
//!   `{x}@(2 + 3)D6`, …
//! * Dynamic expressions: `3D(2D6)`, `{x}: ({x}D3)D8`, …
//!
//! A standard die with zero or fewer faces always rolls `0`, so `3D-6` is `0`.
//! A drop clause without a count drops a single die, and a count of zero or
//! less drops nothing. A keep clause without a count keeps a single die, and a
//! count of zero or less keeps nothing. A keep counts from the dice that
//! earlier clauses left kept, so `4D6 drop lowest keep lowest 2` keeps the
//! second and third lowest dice, but `4D6 keep lowest 2 drop lowest` keeps only
//! the second lowest. A drop or keep count never begins with a minus, so `4D6
//! drop lowest -1` is `(4D6 drop lowest) - 1`, just as it reads. Integer
//! division truncates toward zero, and a division or remainder by zero answers
//! zero.
//!
//! A reroll clause rolls again each die still kept that its predicate matches,
//! once unless it says how many times, so `2D8 reroll ≤ 2 3 times` rolls each
//! die that shows `1` or `2` again until it shows more or has been rolled again
//! three times. A count of zero or less rerolls nothing. An unlimited reroll
//! rolls each matching die again until it no longer matches, so each die falls
//! as though rolled from the faces that the predicate does not match: `1D6
//! reroll = 1 unlimited times` rolls `2` through `6`, each equally likely. If
//! the predicate matches every face of the die, no reroll could ever stop, so
//! instead each matching die is crossed out, and counts as `0`: `3D6 reroll ≤ 6
//! unlimited times` is `0`. A threshold, like a range endpoint or a count, may
//! be a constant, a name, a binding, or a group, and is rolled once, before any
//! die is rolled again, so `1D6 reroll = (1D6)` rerolls against one target. A
//! list holds only integers, as the faces of a custom die do. A range `M..N`
//! holds `M` up to but not including `N`, and `M..=N` holds `N` too, and a
//! range that is empty or inverted, such as `5..2`, matches nothing. `M..=N`
//! differs from `[M:N]` by design: `[M:N]` rolls one value of the range, but
//! `M..=N` names every value of it. Like drops and keeps, rerolls apply in the
//! order written, each to the dice that the clauses before it left kept, so
//! `4D6 drop lowest reroll = 1` rerolls the `1`s that survive the drop, but
//! `4D6 reroll = 1 drop lowest` drops the lowest die after the reroll.
//!
//! An explode clause rolls another die for each die still kept that its
//! predicate matches, and another for each new die that matches in turn, once
//! unless it says how many times, so `1D6 explode = 6 2 times` rolls a second
//! die on a `6`, and a third if the second shows `6` too. A count of zero or
//! less explodes nothing, and an unlimited explode rolls until a new die no
//! longer matches. A die and every die that explodes from it form a
//! [_chain_](RollingRecord::chains), which counts as one die, worth the sum of
//! its dice, toward the total and toward every later drop or keep: `5D10
//! explode = 10 keep highest 3` keeps the three highest chains, and a drop or
//! keep that crosses out a chain crosses out every die of it. A later reroll
//! acts on each die of a chain alone, and its replacement takes the die's place
//! in the chain, so `1D6 explode = 6 reroll = 1` rerolls the `1` of the chain
//! `6, 1`, but a later explode extends only the last die of each chain. If the
//! predicate of an unlimited explode matches every face of the die, no chain
//! could ever end, so instead each matching chain _saturates_: it rolls nothing
//! more, and is worth `2147483647`, the greatest value, if the mean face value
//! is positive, `-2147483648`, the least, if it is negative, or `0` if it is
//! `0`, so `3D6 explode ≥ 1 ∞ times` is `2147483647`. Later rerolls and
//! explodes leave a saturated chain alone, but drops and keeps still count it,
//! worth its saturated value. Thresholds, range endpoints, and counts are
//! rolled once, before any die explodes, as for a reroll, and explodes apply in
//! the order written, like every other clause, so `5D10 keep highest 3 explode
//! = 10` explodes only the three dice that the keep left kept. Other kinds of
//! explosion are not yet supported: on a total, or on a condition of the whole
//! pool, such as doubles; downward, subtracting what the new dice show;
//! penetrating, each new die counting one less; and doubling.
//!
//! A call of `highest` or `lowest` takes two or more arguments, each a full
//! expression, separated by commas, and answers the greatest or least of their
//! values, so `lowest({POW} * 5, 99)` caps a value at `99`, and `highest(1D6 -
//! 2, 1)` floors one at `1`. Its arguments are values, not pools of dice:
//! `highest(4D6)` would answer the sum of `4D6`, not its highest die, which is
//! `4D6 keep highest`. So a call of one argument is an error, for which the
//! [diagnostics](#diagnostics-and-validation) suggest `4D6 keep highest`. Every
//! argument is evaluated, left to right, and nothing short-circuits, so every
//! die that any argument rolls appears in the records of the evaluation. A call
//! may stand wherever an expression may begin, but must be grouped as a dice
//! count, faces, the count of a clause, or an operand of a reroll or explode,
//! as in `(highest({x}, 1))D6`. Within a drop or keep clause, `lowest` and
//! `highest` still name its direction, so `4D6 drop lowest(2)` drops the lowest
//! `2` dice.
//!
//! A [rolling record](RollingRecord) keeps every die that it rolls, in the
//! order rolled, whatever becomes of it. A drop or keep crosses out each die
//! that it drops, and of equal dice, the first rolled. A reroll crosses out
//! each die that it rolls again, and appends the die's replacement,
//! [linked](Origin::Replaces) to the die that it replaces. An explode appends
//! each die that it rolls, [linked](Origin::Extends) to the die that it
//! extends, which stays kept, and a chain that saturates appends one
//! [die](Origin::Saturates), which stands for its endless dice and shows `∞`,
//! `-∞`, or `0`. So the whole [chain](RollingRecord::chains) of each die can be
//! traced by its links, wherever its dice lie in the record. A record shows
//! each crossed-out die with a `~`, but not its links, so `3D4 reroll = 1`
//! might show `3D4: [2, ~1, 4, 3]`, `2D6 explode = 6` might show `2D6: [6, 6,
//! 4, 1]`, and `2D6 explode ≥ 1 ∞ times` might show `2D6: [3, 5, ∞, ∞]`. Only
//! the [dice still kept](RollingRecord::kept) count toward the total, or toward
//! any later clause. Of chains of equal totals, a drop or keep compares their
//! dice in ascending order, so that the chain `6, 1` is lower than the chain
//! `5, 2`, and of identical chains, crosses out the first rolled.
//!
//! Environmental variables permit background state to be associated with an
//! evaluator, while formal parameters permit dynamic state to be passed into
//! each evaluation. Both features can be used to parameterize dice expressions
//! and make them more flexible. Environmental variables could easily cover, for
//! example, the attributes and skills of a character in an RPG, while formal
//! parameters could cover the situational modifiers applied to a particular
//! roll.
//!
//! Subexpression naming binds the integer result of a parenthesized
//! subexpression to a name with `{name}@(expr)`, making it available as
//! `{name}` at any later position. Every name is written in braces, whether it
//! names a formal parameter, an environmental variable, or a binding. The
//! braces free a name to contain any visible character but a brace, so
//! `{weapon: 2/3}`, `{$env|weapon}`, and `{🎲}` are all names. A name may
//! contain whitespace of any kind, so a long name may be broken over lines, but
//! a name is never distinguished by its whitespace: whitespace just inside the
//! braces is not part of it, so `{ x }` is `{x}`, and every run of whitespace
//! within it collapses to a single space, so `{a  b}`, and `{a` and `b}` on
//! separate lines, are both `{a b}`. Supply an environmental variable by this
//! [canonical](parser::canonical_name) name, e.g., `a b`. The bound expression
//! is evaluated exactly once — even when it contains dice — so `{x}@(3D6)`
//! rolls its dice a single time and reuses the total wherever `{x}` appears. A
//! name must be referenced only after it is bound, and binding names share a
//! single namespace with formal parameters and environmental variables, so a
//! binding may not reuse any of their names.
//!
//! An expression may be embedded in a host's own text, such as a chat message,
//! and found there without parsing it. Outside braces, an expression uses only
//! printable ASCII, tabs, line breaks, and `× ÷ ≠ ≤ ≥ ∞`, with `−`, `∈`, and
//! `⚀` through `⚅` reserved for notation to come. Braces never nest, so a `{`
//! always closes at the next `}`. A host may therefore delimit expressions with
//! any other character, as in `«4D6 drop lowest»`, and find the end of one at
//! the first such character outside braces. This is a permanent guarantee of
//! the language, which [`parser::is_unbraced_char`] states in code. Braced text
//! that begins with `#`, as in `{#x}`, is reserved for notation other than
//! names, which will also end at the first `}`, so a name may contain `#`, as
//! in `{tag#a}`, but may not begin with one. See the
//! [parser](parser#embedding) for details.
//!
//! Names have been braced everywhere since `0.13.0`. Sources in the earlier
//! syntax, such as `x, y: {x} + {y}` and `x@(3D6) + {x}`, no longer parse, but
//! the [diagnostics](#diagnostics-and-validation) migrate them.
//!
//! ## Examples
//!
//! ### One-shot evaluation
//!
//! Rolling one standard six-sided die:
//!
//! ```rust
//! use xdy::evaluate;
//! use rand::rng;
//!
//! let result = evaluate("1d6", vec![], vec![], &mut rng()).unwrap();
//!
//! assert!(1 <= result.result && result.result <= 6);
//! assert!(result.records.len() == 1);
//! assert!(result.records[0].dice.len() == 1);
//! assert!(1 <= result.records[0].dice[0].value && result.records[0].dice[0].value <= 6);
//! ```
//!
//! Rolling a variable number of dice, using an argument named `x` to supply the
//! number of dice to roll:
//!
//! ```rust
//! use xdy::evaluate;
//! use rand::rng;
//!
//! let result = evaluate("{x}: {x}D6", vec![3], vec![], &mut rng()).unwrap();
//!
//! assert!(3 <= result.result && result.result <= 18);
//! assert!(result.records.len() == 1);
//! assert!(result.records[0].dice.len() == 3);
//! assert!(1 <= result.records[0].dice[0].value && result.records[0].dice[0].value <= 6);
//! assert!(1 <= result.records[0].dice[1].value && result.records[0].dice[1].value <= 6);
//! assert!(1 <= result.records[0].dice[2].value && result.records[0].dice[2].value <= 6);
//! ```
//!
//! Rolling a variable number of dice, using an external variable named `x` to
//! supply the number of dice to roll:
//!
//! ```rust
//! use xdy::evaluate;
//! use rand::rng;
//!
//! let result =
//!     evaluate("{x}D6", vec![], vec![("x", 3)], &mut rng()).unwrap();
//!
//! assert!(3 <= result.result && result.result <= 18);
//! assert!(result.records.len() == 1);
//! assert!(result.records[0].dice.len() == 3);
//! assert!(1 <= result.records[0].dice[0].value && result.records[0].dice[0].value <= 6);
//! assert!(1 <= result.records[0].dice[1].value && result.records[0].dice[1].value <= 6);
//! assert!(1 <= result.records[0].dice[2].value && result.records[0].dice[2].value <= 6);
//! ```
//!
//! Evaluating an arithmetic expression involving different types of dice:
//!
//! ```rust
//! use xdy::evaluate;
//! use rand::rng;
//!
//! let result = evaluate("1d6 + 2d8 - 1d10", vec![], vec![], &mut rng()).unwrap();
//!
//! assert!(-7 <= result.result && result.result <= 21);
//! assert!(result.records.len() == 3);
//! assert!(result.records[0].dice.len() == 1);
//! assert!(result.records[1].dice.len() == 2);
//! assert!(result.records[2].dice.len() == 1);
//! assert!(1 <= result.records[0].dice[0].value && result.records[0].dice[0].value <= 6);
//! assert!(1 <= result.records[1].dice[0].value && result.records[1].dice[0].value <= 8);
//! assert!(1 <= result.records[1].dice[1].value && result.records[1].dice[1].value <= 8);
//! assert!(
//!     1 <= result.records[2].dice[0].value
//!         && result.records[2].dice[0].value <= 10
//! );
//! ```
//!
//! Binding a subexpression to a name with `{name}@(expr)` and reusing it as
//! `{name}`. The bound `3D6` is rolled exactly once and its total is reused, so
//! the result is twice that total and only a single rolling record is produced:
//!
//! ```rust
//! use xdy::evaluate;
//! use rand::rng;
//!
//! let result = evaluate("{x}@(3D6) + {x}", vec![], vec![], &mut rng()).unwrap();
//!
//! assert!(result.records.len() == 1);
//! assert!(result.records[0].dice.len() == 3);
//!
//! let total = result.records[0].kept().iter().sum::<i32>();
//! assert!(3 <= total && total <= 18);
//! assert!(result.result == 2 * total);
//! ```
//!
//! Rerolling every `1` without limit. Each die that showed a `1` stays in the
//! rolling record, crossed out, and its replacement follows the dice already
//! rolled, linked to it:
//!
//! ```rust
//! use xdy::{Fate, Origin, evaluate};
//! use rand::rng;
//!
//! let result =
//!     evaluate("3D4 reroll = 1 unlimited times", vec![], vec![], &mut
//!     rng()).unwrap();
//! let record = &result.records[0];
//!
//! // Three dice are kept, none of which shows a `1`, and only they count.
//! let kept = record.kept();
//! assert!(kept.len() == 3);
//! assert!(kept.iter().all(|&value| 2 <= value && value <= 4));
//! assert!(result.result == kept.iter().sum::<i32>());
//!
//! // Every die crossed out showed a `1`, and a later die replaces it.
//! for (index, die) in record.dice.iter().enumerate() {
//!     if die.fate == Fate::Rerolled {
//!         assert!(die.value == 1);
//!         assert!(record.dice[index + 1..].iter().any(|d| d.origin ==
//!         Origin::Replaces(index)));
//!     }
//! }
//! ```
//!
//! Exploding every `10` and keeping the three highest chains. Each die that a
//! `10` explodes follows the dice already rolled, [linked](Origin::Extends) to
//! the `10`, which stays kept, and the keep crosses out the two lowest
//! [chains](RollingRecord::chains) whole:
//!
//! ```rust
//! use xdy::{Fate, Origin, evaluate};
//! use rand::rng;
//!
//! let result = evaluate(
//!     "5D10 explode = 10 keep highest 3",
//!     vec![],
//!     vec![],
//!     &mut rng()
//! )
//! .unwrap();
//! let record = &result.records[0];
//!
//! // Every die that an explode rolled extends a `10`.
//! for die in &record.dice {
//!     if let Origin::Extends(index) = die.origin {
//!         assert!(record.dice[index].value == 10);
//!     }
//! }
//!
//! // Five chains, each worth the sum of its dice, and each kept or crossed
//! // out whole.
//! let chains = record.chains();
//! assert!(chains.len() == 5);
//! let worth = |chain: &Vec<usize>| {
//!     chain.iter().map(|&i| record.dice[i].value).sum::<i32>()
//! };
//! let (kept, crossed): (Vec<_>, Vec<_>) = chains
//!     .iter()
//!     .partition(|chain| record.dice[chain[0]].fate == Fate::Kept);
//! assert!(kept.len() == 3);
//! for chain in &chains {
//!     let fate = record.dice[chain[0]].fate;
//!     assert!(chain.iter().all(|&i| record.dice[i].fate == fate));
//! }
//!
//! // The three chains kept are worth at least as much as the two crossed
//! // out, and the total is their sum.
//! let least_kept = kept.iter().map(|chain| worth(chain)).min().unwrap();
//! assert!(crossed.iter().all(|chain| worth(chain) <= least_kept));
//! let total = kept.iter().map(|chain| worth(chain)).sum::<i32>();
//! assert!(result.result == total);
//! ```
//!
//! ### Repeated evaluation
//!
//! Compiling and optimizing a dice expression and evaluating it multiple times:
//!
//! ```rust
//! use xdy::{compile, Evaluator};
//! use rand::rng;
//!
//! let function = compile("3D6")?;
//! let mut evaluator = Evaluator::new(function);
//! let results = (0..10)
//!     .flat_map(|_| evaluator.evaluate(vec![], &mut rng()))
//!     .collect::<Vec<_>>();
//!
//! assert!(results.len() == 10);
//! assert!(results.iter().all(|result| 3 <= result.result && result.result <= 18));
//! # Ok::<(), xdy::EvaluationError>(())
//! ```
//!
//! Compiling and optimizing a dice expression with formal parameters and
//! evaluating it multiple times with different arguments:
//!
//! ```rust
//! use xdy::{compile, Evaluator};
//! use rand::rng;
//!
//! let function = compile("{x}: 1D6 + {x}")?;
//! let mut evaluator = Evaluator::new(function);
//! let results = (0..10)
//!    .flat_map(|x| evaluator.evaluate(vec![x], &mut rng()))
//!    .collect::<Vec<_>>();
//!
//! assert!(results.len() == 10);
//! (0..10).for_each(|i| {
//!    let x = i as i32;
//!    assert!(1 + x <= results[i].result && results[i].result <= 6 + x);
//! });
//! # Ok::<(), xdy::EvaluationError>(())
//! ```
//!
//! Compiling and optimizing a dice expression with environmental variables and
//! evaluating it multiple times:
//!
//! ```rust
//! use xdy::{compile, Evaluator};
//! use rand::rng;
//!
//! let function = compile("1D6 + {x}")?;
//! let mut evaluator = Evaluator::new(function);
//! evaluator.bind("x", 3)?;
//! let results = (0..10)
//!    .flat_map(|_| evaluator.evaluate(vec![], &mut rng()))
//!    .collect::<Vec<_>>();
//!
//! assert!(results.len() == 10);
//! assert!(
//!     results.iter().all(|result| 4 <= result.result && result.result <= 9)
//! );
//! # Ok::<(), xdy::EvaluationError>(())
//! ```
//!
//! ### Bounds analysis
//!
//! Computing the bounds of a dice expression, without rolling anything:
//!
//! ```rust
//! use xdy::{compile, Evaluator};
//!
//! let function = compile("3D6 + 1D8")?;
//! let evaluator = Evaluator::new(function);
//! let bounds = evaluator.bounds_over([], [])?;
//!
//! assert_eq!(bounds.value, (4, 26).into());
//! assert_eq!(bounds.count, Some(1728));
//! # Ok::<(), xdy::EvaluationError>(())
//! ```
//!
//! Bindings need not be single values. Each may be an interval, and each may be
//! omitted; an omitted binding is bounded by the whole of `i32`, so the bounds
//! remain sound no matter how little the caller knows:
//!
//! ```rust
//! use xdy::{compile, Evaluator};
//!
//! let function = compile("{x}: {x}D6 + {y}")?;
//! let evaluator = Evaluator::new(function);
//!
//! // Roll between 1 and 20 dice, and add a `y` known to be 3.
//! let bounds =
//!     evaluator.bounds_over([Some((1, 20).into())], [("y", 3.into())])?;
//! assert_eq!(bounds.value, (4, 123).into());
//! // The outcome count is exact only when every binding is a single value, so
//! // an interval binding withdraws it rather than inventing one.
//! assert_eq!(bounds.count, None);
//!
//! // Say nothing about `y`, and the bounds say so in turn.
//! let bounds = evaluator.bounds_over([Some((1, 20).into())], [])?;
//! assert_eq!(bounds.value, (i32::MIN + 1, i32::MAX).into());
//! # Ok::<(), xdy::EvaluationError>(())
//! ```
//!
//! ### Dice budgets
//!
//! Evaluation costs time and memory in proportion to the dice it rolls, and an
//! expression like `{x}D6` rolls as many dice as `x` says, which may be over
//! two billion. When the expression or its bindings are untrusted, evaluate
//! within a dice budget. A roll that would exceed what remains of the budget is
//! refused before it rolls anything, and a successful evaluation reports the
//! dice it rolled, so one budget can be carried across several evaluations:
//!
//! ```rust
//! use rand::rng;
//! use xdy::{compile, EvaluationError, Evaluator};
//!
//! let mut evaluator = Evaluator::new(compile("{x}: {x}D6")?);
//!
//! let evaluation = evaluator.evaluate_metered([3], &mut rng(), 10)?;
//! assert_eq!(evaluation.dice, 3);
//!
//! let error = evaluator.evaluate_metered([i32::MAX], &mut rng(), 10);
//! assert_eq!(
//!     error,
//!     Err(EvaluationError::DiceBudgetExhausted {
//!         requested: i32::MAX as u64,
//!         remaining: 10,
//!         consumed: 0
//!     })
//! );
//! # Ok::<(), EvaluationError>(())
//! ```
//!
//! Bounds analysis reports the worst case, so a caller can compare it against a
//! budget without evaluating anything:
//!
//! ```rust
//! use xdy::{compile, Evaluator};
//!
//! let evaluator = Evaluator::new(compile("{x}: ({x}D4)D6")?);
//! let bounds = evaluator.bounds_over([Some((1, 3).into())], [])?;
//! assert_eq!(bounds.dice, 15);
//! # Ok::<(), xdy::EvaluationError>(())
//! ```
//!
//! ### Probability distributions
//!
//! Computing the exact probability [distribution](Distribution) of a dice
//! expression costs far more than rolling it, and how much more depends on the
//! expression and its bindings. So a distribution is built in two stages. First
//! [plan](Evaluator::plan_distribution) it, which
//! [estimates](DistributionPlan::estimate) its [cost](Cost) without computing
//! any weight. Then [build](DistributionPlan::build) it, within a
//! [budget](Budget) of _steps_, the operations on weights, and _cells_, the
//! entries of distributions alive at once. Every operation of the build charges
//! the most that it may take before it takes any, so one that would exceed the
//! budget is refused before it expands anything, and a budget that covers the
//! estimate never refuses:
//!
//! ```rust
//! use xdy::{BuildError, Budget, Evaluator, Unobserved, Weight, compile};
//!
//! let evaluator = Evaluator::new(compile("{n}: {n}D6")?);
//! let budget = Budget {
//!     steps: 1_000_000,
//!     cells: 1_000_000
//! };
//!
//! let plan = evaluator.plan_distribution([10])?;
//! let estimate = plan.estimate();
//! assert!(estimate.steps <= budget.steps && estimate.cells <= budget.cells);
//! let distribution = plan.build(budget, &Unobserved)?;
//! assert_eq!(distribution.total(), &Weight::from(6u64.pow(10)));
//!
//! // Over two billion dice cost more than the budget allows. A caller may
//! // refuse the function by its estimate, before building anything; otherwise
//! // the build refuses it, and the refusal carries the estimate.
//! let plan = evaluator.plan_distribution([i32::MAX])?;
//! assert!(plan.estimate().steps > budget.steps);
//! assert!(matches!(
//!     plan.build(budget, &Unobserved),
//!     Err(BuildError::BudgetExhausted { .. })
//! ));
//! # Ok::<(), Box<dyn std::error::Error>>(())
//! ```
//!
//! The build [reports](Progress::report) its [usage](Usage) so far, and the
//! estimate, at every charge, so a caller may show its progress, and cancel
//! it, as when a user presses Cancel. A cancelled build answers no
//! distribution:
//!
//! ```rust
//! use std::{cell::Cell, ops::ControlFlow};
//!
//! use xdy::{BuildError, Budget, Cost, Evaluator, Usage, compile};
//!
//! let evaluator = Evaluator::new(compile("100D6")?);
//! let plan = evaluator.plan_distribution([])?;
//! let done = Cell::new(0.0);
//! let progress = |consumed: Usage, estimate: &Cost| {
//!     // Show the fraction of the estimated steps taken so far, and cancel the
//!     // build halfway through.
//!     done.set(consumed.steps as f64 / estimate.steps as f64);
//!     if done.get() < 0.5
//!     {
//!         ControlFlow::Continue(())
//!     }
//!     else
//!     {
//!         ControlFlow::Break(())
//!     }
//! };
//! assert_eq!(
//!     plan.build(Budget::UNLIMITED, &progress),
//!     Err(BuildError::Cancelled)
//! );
//! assert!(done.get() >= 0.5);
//! # Ok::<(), Box<dyn std::error::Error>>(())
//! ```
//!
//! When the estimate exceeds what a caller will spend,
//! [sampling](Evaluator::sample) estimates the distribution instead, by
//! evaluating the function many times within one dice budget across every
//! evaluation. The estimate also [classifies](Class) the function, which
//! explains its cost: the function below multiplies random values pairwise, so
//! the build enumerates their pairs. The counts of a sample are exact, but the
//! distribution that they describe is only an estimate, so they are
//! [`Sampled`], never a bare [`Distribution`]. The Dvoretzky–Kiefer–Wolfowitz
//! inequality [bounds](Sampled::error_bound) the error of the whole estimate:
//! at confidence `1 - δ`, after `n` samples, the cumulative distribution
//! function of the counts is within `ε = √(ln(2/δ) / 2n)` of the exact one at
//! every outcome at once:
//!
//! ```rust
//! use std::num::NonZeroU64;
//!
//! use rand::rng;
//! use xdy::{Budget, Evaluator, Probability, Weight, compile};
//!
//! let mut evaluator = Evaluator::new(compile("1D1000 * 1D1000 * 1D1000")?);
//! let budget = Budget {
//!     steps: 1_000_000,
//!     cells: 1_000_000
//! };
//! let estimate = evaluator.plan_distribution([])?.estimate();
//! assert!(estimate.steps > budget.steps);
//! assert!(estimate.class.pairwise);
//!
//! let n = NonZeroU64::new(10_000).unwrap();
//! let sampled = evaluator.sample([], &mut rng(), n, 3 * 10_000)?;
//! assert_eq!(sampled.counts().total(), &Weight::from(10_000u32));
//!
//! // At 95% confidence, every cumulative probability is within 0.0136 of
//! // exact.
//! let confidence = Probability::new(Weight::from(19u8), Weight::from(20u8))?;
//! assert_eq!(format!("{:.4}", sampled.error_bound(&confidence)), "0.0136");
//! # Ok::<(), Box<dyn std::error::Error>>(())
//! ```
//!
//! A limited explode has an exact distribution, and so does an unlimited one
//! whose predicate matches every face, which saturates. But an unlimited
//! explode that does not may grow a chain without bound, so its distribution
//! has no exact weights that the build could finish computing. The build
//! refuses it with [`BuildError::Unbounded`], whatever the budget, before it
//! charges anything, and its estimate exceeds every budget but the
//! [unlimited](Budget::UNLIMITED) one. No greater budget would help, so
//! [sample](Evaluator::sample) it instead:
//!
//! ```rust
//! use std::num::NonZeroU64;
//!
//! use rand::rng;
//! use xdy::{BuildError, Budget, Evaluator, Unobserved, Weight, compile};
//!
//! let budget = Budget {
//!     steps: 1_000_000,
//!     cells: 1_000_000
//! };
//!
//! // A `6` explodes at most twice, so the total is never `6` or `12`, and is
//! // `18`, three `6`s, once in `216`.
//! let evaluator = Evaluator::new(compile("1D6 explode = 6 2 times")?);
//! let distribution =
//!     evaluator.plan_distribution([])?.build(budget, &Unobserved)?;
//! assert_eq!(distribution.total(), &Weight::from(216u32));
//! assert_eq!(distribution.get(6), &Weight::from(0u32));
//! assert_eq!(distribution.get(12), &Weight::from(0u32));
//! assert_eq!(distribution.get(18), &Weight::from(1u32));
//!
//! // Without a limit, a chain may hold any number of `6`s.
//! let mut evaluator = Evaluator::new(compile("1D6 explode = 6 ∞ times")?);
//! let plan = evaluator.plan_distribution([])?;
//! assert!(plan.estimate().steps > budget.steps);
//! assert_eq!(plan.build(budget, &Unobserved), Err(BuildError::Unbounded));
//!
//! let n = NonZeroU64::new(10_000).unwrap();
//! let sampled = evaluator.sample([], &mut rng(), n, 1_000_000)?;
//! assert_eq!(sampled.counts().total(), &Weight::from(10_000u32));
//! # Ok::<(), Box<dyn std::error::Error>>(())
//! ```
//!
//! ## Diagnostics and validation
//!
//! The [`compile`] and [`evaluate`] happy path returns typed
//! [`CompilationError`] and [`EvaluationError`] values; for editor-style
//! feedback — rich error reports, suggested fixes, caret-precise source spans —
//! use the [`diagnostics::diagnose`] entry point instead. It runs the full sad
//! path: a single recovering parse that diagnoses and repairs each parser
//! error in turn, or, if the source parses cleanly, a semantic [`Validator`]
//! pass over the parsed AST. The validator catches duplicate formal parameter
//! names, and enforces the invariants of local bindings: no binding may collide
//! with a formal parameter, bind a name that another binding binds, or follow a
//! reference to its name. Further checks will land as language features are
//! added.
//!
//! Each [`Suggestion`](diagnostics::Suggestion) is a list of edits of the
//! original source, which [`Suggestion::apply`](diagnostics::Suggestion::apply)
//! applies in the manner of an editor's quick fix, and the fully corrected
//! source is ready when every error was fixable. The doctor also migrates
//! sources written in the syntax that preceded `0.13.0`:
//!
//! ```rust
//! use xdy::diagnostics::{DiagnosticKind, diagnose};
//!
//! let result = diagnose("x, y: {x}D{y}");
//! assert!(result.diagnostics.iter().all(|diagnostic| matches!(
//!     diagnostic.kind,
//!     DiagnosticKind::BareIdentifier
//! )));
//! assert_eq!(result.corrected_source.as_deref(), Some("{x}, {y}: {x}D{y}"));
//! ```
//!
//! The doctor also explains that the arguments of `highest` and `lowest` are
//! values, not pools of dice, and suggests the keep clause that was likely
//! meant:
//!
//! ```rust
//! use xdy::diagnostics::{DiagnosticKind, diagnose};
//!
//! let result = diagnose("highest(4D6)");
//! assert_eq!(result.diagnostics.len(), 1);
//! assert!(matches!(
//!     result.diagnostics[0].kind,
//!     DiagnosticKind::LoneArgument
//! ));
//! assert_eq!(result.corrected_source.as_deref(), Some("4D6 keep highest"));
//! ```
//!
//! Every AST node carries a [`SourceSpan`] referencing its byte range in the
//! original input. Semantic errors and diagnostics propagate these spans
//! end-to-end, enabling precise highlighting and the forthcoming `xdy!`
//! procedural macro's `compile_error!` translation. The [`Spanned`] trait
//! offers uniform `span()` access plus an `untethered()` operation for
//! position-independent structural comparison (useful for tests and for the
//! S-expression round-trip in the [`s_expr`] module).
//!
//! ## Classification
//!
//! For syntax highlighting, [`classify::classify`] tags the tokens of an
//! expression's source with their semantic roles. A [`Role`](classify::Role)
//! says what a token _is_, never how to show it, so a host maps roles into its
//! own styles. The roles tell apart what the grammar does: counts and constants
//! from faces, the dice operator, the keywords of each kind of clause, the
//! arithmetic operators grouped by precedence, each kind of delimiter, and
//! names, resolved as formal parameters, local bindings, or external variables,
//! and as declarations or references. Each [`Token`](classify::Token) holds
//! its span, as byte offsets into the source, its role, and, for a parenthesis
//! or bracket, its nesting [depth](classify::Token::depth), so that a surface
//! may color delimiters by depth. Classification derives every token from the
//! parser itself, so it never disagrees with the language. It is total:
//! malformed or unfinished text, such as an editor's buffer mid-keystroke, is
//! read by the doctor's recovering parse, and whatever that cannot make sense
//! of is [`Unrecognized`](classify::Role::Unrecognized). It neither compiles
//! nor optimizes, and takes time linear in the length of the source, so it may
//! run on every keystroke:
//!
//! ```rust
//! use xdy::classify::{Role, classify};
//!
//! let source = "{x}@(4D6 drop lowest) + {x";
//! let tokens = classify(source);
//! let roles = tokens
//!     .iter()
//!     .map(|token| (&source[token.span.start..token.span.end], token.role))
//!     .collect::<Vec<_>>();
//! assert_eq!(
//!     roles,
//!     [
//!         ("{", Role::NameBrace),
//!         ("x", Role::BindingDeclaration),
//!         ("}", Role::NameBrace),
//!         ("@", Role::Bind),
//!         ("(", Role::Parenthesis),
//!         ("4", Role::Constant),
//!         ("D", Role::DiceOperator),
//!         ("6", Role::Face),
//!         ("drop", Role::Selection),
//!         ("lowest", Role::Direction),
//!         (")", Role::Parenthesis),
//!         ("+", Role::Additive),
//!         ("{", Role::NameBrace),
//!         ("x", Role::BindingReference)
//!     ]
//! );
//! assert_eq!(tokens[4].depth, Some(0));
//! ```
//!
//! A host that embeds expressions need not classify one to find where it ends:
//! the [embedding guarantee](parser#embedding) settles that by lexis alone.
//!
//! ## Localization
//!
//! Every message that `xDy` may show a person — the text of an error, of a
//! diagnostic, of a related label, and the description of a suggested fix or of
//! a placeholder — is a [`Text`](text::Text): a message of the
//! [catalog](text::catalog) and the arguments that its template interpolates. A
//! message has a stable [id](text::Message::id), such as
//! `xdy-expected-operand-after`, and an English
//! [template](text::Message::template), such as
//! ``expected operand after `«operator: Code»` ``, whose placeholders name
//! their arguments and say what sort of value each is: source text, which is
//! never translated, a nested phrase, or a number. Every error type, and
//! [`DiagnosticKind`](diagnostics::DiagnosticKind), implements
//! [`Localizable`](text::Localizable), which answers its text, and its
//! [`Display`](std::fmt::Display) renders that text in English, so a caller
//! that needs only English needs nothing else.
//!
//! A host that shows `xDy`'s errors in other languages translates each message
//! of the [`CATALOG`](text::catalog::CATALOG) once, keyed by its id, and
//! renders a text by looking up its message, rendering each nested phrase the
//! same way, and interpolating the arguments by name. It needs no knowledge of
//! what each error means, and `xDy` needs no localization library: the catalog
//! is data, and [`fluent_source`](text::fluent_source) writes it as a
//! [Fluent](https://projectfluent.org) resource for a host that keeps its
//! translations in Fluent. The ids and the placeholders of the catalog are
//! public API, held to semantic versioning:
//!
//! ```rust
//! use xdy::{
//!     diagnostics::diagnose,
//!     text::{Text, Value}
//! };
//!
//! let result = diagnose("3D6 +");
//! let message = &result.diagnostics[0].message;
//! assert_eq!(message.to_string(), "expected operand after `+`");
//! assert_eq!(message.message.id, "xdy-expected-operand-after");
//! assert_eq!(message.arg("operator"), Some(&Value::code("+")));
//!
//! /// Render a text with a host's translations, falling back to English.
//! fn render(
//!     text: &Text,
//!     translate: &dyn Fn(&str) -> Option<&'static str>
//! ) -> String
//! {
//!     let template =
//!         translate(text.message.id).unwrap_or(text.message.template);
//!     let mut rendered = template.to_string();
//!     for (name, kind) in text.message.placeholders()
//!     {
//!         let value = match text.arg(name)
//!         {
//!             Some(Value::Phrase(phrase)) => render(phrase, translate),
//!             Some(value) => value.to_string(),
//!             None => continue
//!         };
//!         rendered = rendered.replace(&format!("«{name}: {kind:?}»"), &value);
//!     }
//!     rendered
//! }
//!
//! let french = |id: &str| match id
//! {
//!     "xdy-expected-operand-after" =>
//!     {
//!         Some("opérande attendu après `«operator: Code»`")
//!     },
//!     _ => None
//! };
//! assert_eq!(render(message, &french), "opérande attendu après `+`");
//! ```
//!
//! ## Performance
//!
//! `xDy` is _very fast_. Consider the following dice expression, where `x = 5`,
//! `y = 2`, and `z = 2`:
//!
//! ```text
//! {x}, {y}, {z}: {x}D[-1, 0, 1, 3, 5] drop lowest {y} drop highest {z}
//! ```
//!
//! This dice expression involves argument binding, custom dice, and dropping
//! values: roll `5` custom dice, each with faces `[-1, 0, 1, 3, 5]`, drop the
//! `2` lowest results, and drop the `2` highest results, leaving only `1` die.
//! On a 2026 MacBook Pro, `xDy` compiled and optimized this expression with
//! mean time `5.304 µs` and evaluated it with mean time `115.92 ns`.
//! Furthermore, `xDy` estimated the cost of its exact probability distribution
//! with mean time `1.192 µs` and computed the distribution with mean time
//! `4.593 µs`, where the enumerating builders of `0.13.0` took `1038.18 µs`
//! serially and `702.56 µs` in parallel.
//!
//! `xDy` provides a six-pass optimizer that rewrites IR into more efficient
//! forms. The optimizer folds constant expressions, performs strength-reducing
//! operations, eliminates common subexpressions, eliminates dead code, and
//! coalesces registers. The optimizer also puts the operands of commutative
//! operations in canonical order and merges chained constants, to improve
//! opportunities for constant folding and strength reduction. Every pass is
//! exact: an optimized function answers exactly what the unoptimized one does,
//! even where arithmetic saturates. The optimizer runs its passes repeatedly,
//! in predefined order, until a fixed point is reached, and then coalesces
//! registers once. It takes time linear in the length of the function, except
//! that each reroll or explode takes time proportional to the runs of
//! consecutive faces of its die, so many rerolls or explodes of custom dice
//! with many scattered faces take longer. [`compile`] and [`evaluate`] optimize
//! fully; [`compile_unoptimized`] and [`evaluate_unoptimized`] skip the
//! optimizer, and [`StandardOptimizer`] runs any chosen set of [`Passes`].
//!
//! In `0.13.0`, the parser became an explicit-stack engine, and every other
//! stage followed, so parsing, compilation, optimization, and diagnosis take
//! time linear in the length of their input, and none of them consumes more of
//! the machine stack for deeply nested input than for shallow input.
//!
//! ## Safety
//!
//! `xDy` is designed to be well-behaved for all inputs. Dice expression values
//! are `i32` and all arithmetic operations saturate on overflow or underflow.
//! Nothing recurses in proportion to its input: the parser, the validator, the
//! compiler, and the diagnostics handle expressions nested up to a million
//! deep, or as deep as fits in a source of several megabytes, on a 2 MiB stack,
//! and the optimizer handles functions compiled from expressions nested up to
//! 100,000 deep. When expressions or their bindings are untrusted, [dice
//! budgets](#dice-budgets) bound the work of evaluation, and budgets of steps
//! and cells bound the work of [probability
//! distributions](#probability-distributions). Neither the compiler nor
//! evaluator should panic or cause undefined behavior, even for invalid dice
//! expressions and inputs, though client misuse of vector results can lead to
//! panics. `unsafe` code appears in one place. In the [abstract syntax
//! tree](ast), the [`Drop`] implementation of
//! [`DiceExpression`](ast::DiceExpression) dismantles stacked drop, keep,
//! reroll, and explode clauses (e.g., `4D6 drop lowest keep highest 2 reroll =
//! 1 explode = 6`) without recursion or allocation, moving values out of place
//! and back with [`ptr::read`](std::ptr::read) and
//! [`ptr::write`](std::ptr::write). This is sound because every value has
//! exactly one owner throughout, and nothing can unwind while a value is out of
//! place. Dedicated tests check it under Miri: `cargo +nightly miri test -p xdy
//! --lib tests::ast::test_miri`. No foreign function interfaces are involved.
//!
//! ## Cargo features
//!
//! `xDy` provides one optional feature that can be enabled or disabled in your
//! `Cargo.toml`:
//!
//! * `serde`: Implements the `Serialize` and `Deserialize` traits for various
//!   types. Deserialization refuses a value that breaks its type's invariants,
//!   such as a [`Function`] that is not [well formed](Function::validate). This
//!   feature requires the `serde` crate, and is enabled by default.

/// The examples of the project README, which rustdoc compiles and runs as
/// doctests, so that they stay in step with the API.
#[cfg(doctest)]
#[doc = include_str!("../../README.md")]
struct ReadmeDoctests;

mod assembler;
pub mod ast;
pub mod classify;
mod compiler;
pub mod diagnostics;
mod distribution;
mod evaluator;
mod ir;
mod optimizer;
pub mod parser;
mod primitives;
pub mod s_expr;
mod span;
#[cfg(any(test, feature = "bench"))]
pub mod support;
#[cfg(test)]
mod tests;
pub mod text;
mod validator;

pub use assembler::*;
pub use compiler::*;
pub use distribution::*;
pub use evaluator::*;
pub use ir::*;
pub use optimizer::*;
pub use parser::Parser;
pub use primitives::*;
pub use span::*;
pub use validator::*;

////////////////////////////////////////////////////////////////////////////////
//                           Convenient evaluation.                           //
////////////////////////////////////////////////////////////////////////////////

/// Evaluate the dice expression using the given arguments, environment, and
/// pseudo-random number generator (`pRNG`). Missing external variables default
/// to zero during evaluation, but all parameters must be bound. Do not optimize
/// the function before evaluation.
///
/// This is a one-shot convenience function that compiles and evaluates the
/// dice expression in a single step. If you need to evaluate the same dice
/// expression multiple times, consider [compiling](compile) the function once
/// and reusing it with the [`Evaluator`] type.
///
/// # Parameters
/// - `source`: The source code to compile and evaluate.
/// - `args`: The arguments to the function.
/// - `environment`: The environment in which to evaluate the function, as a
///   vector of external variable bindings. The bindings are pairs of variable
///   names and values. Each name is [canonical](crate::parser::canonical_name),
///   so `{a  b}` is bound as `"a b"`. Missing bindings default to zero.
/// - `rng`: The pseudo-random number generator to use for range and dice rolls.
///
/// # Returns
/// The result of the evaluation.
///
/// # Errors
/// * [`ParseError`](EvaluationError::ParseError) if the source code could not
///   be parsed.
/// * [`DuplicateParameter`](EvaluationError::DuplicateParameter) if the
///   function declares the same formal parameter name more than once.
/// * [`BindingCollidesWithParameter`](EvaluationError::BindingCollidesWithParameter)
///   if a [local binding](crate::ast::Binding) uses a name that is already
///   declared as a formal parameter.
/// * [`DuplicateBinding`](EvaluationError::DuplicateBinding) if the same name
///   is bound more than once within the same function body.
/// * [`UseBeforeBind`](EvaluationError::UseBeforeBind) if a [variable
///   reference](crate::ast::Variable) appears lexically before the
///   [binding](crate::ast::Binding) that introduces its name.
/// * [`BadArity`](EvaluationError::BadArity) if the number of arguments
///   provided disagrees with the number of formal parameters in the function
///   signature.
/// * [`UnrecognizedExternal`](EvaluationError::UnrecognizedExternal) if an
///   external variable is not recognized.
pub fn evaluate_unoptimized<'src, 'env, 'rng, R>(
	source: &'src str,
	args: impl IntoIterator<Item = i32>,
	environment: impl IntoIterator<Item = (&'env str, i32)>,
	rng: &'rng mut R
) -> Result<Evaluation, EvaluationError<'src>>
where
	R: rand::Rng + ?Sized,
	'env: 'src
{
	let function = compile_unoptimized(source)?;
	let mut evaluator = Evaluator::new(function);
	for (name, value) in environment
	{
		evaluator.bind(name, value)?;
	}
	evaluator.evaluate(args, rng)
}

/// Evaluate the dice expression using the given arguments, environment, and
/// pseudo-random number generator (`pRNG`). Missing external variables default
/// to zero during evaluation, but all parameters must be bound. Optimize the
/// function using the [standard optimizer](StandardOptimizer).
///
/// This is a one-shot convenience function that compiles and evaluates the
/// dice expression in a single step. If you need to evaluate the same dice
/// expression multiple times, consider [compiling](compile) the function once
/// and reusing it with the [`Evaluator`] type.
///
/// # Parameters
/// - `source`: The source code to compile and evaluate.
/// - `args`: The arguments to the function.
/// - `environment`: The environment in which to evaluate the function, as a
///   vector of external variable bindings. The bindings are pairs of variable
///   names and values. Each name is [canonical](crate::parser::canonical_name),
///   so `{a  b}` is bound as `"a b"`. Missing bindings default to zero.
/// - `rng`: The pseudo-random number generator to use for range and dice rolls.
///
/// # Returns
/// The result of the evaluation.
///
/// # Errors
/// * [`ParseError`](EvaluationError::ParseError) if the source code could not
///   be parsed.
/// * [`DuplicateParameter`](EvaluationError::DuplicateParameter) if the
///   function declares the same formal parameter name more than once.
/// * [`BindingCollidesWithParameter`](EvaluationError::BindingCollidesWithParameter)
///   if a [local binding](crate::ast::Binding) uses a name that is already
///   declared as a formal parameter.
/// * [`DuplicateBinding`](EvaluationError::DuplicateBinding) if the same name
///   is bound more than once within the same function body.
/// * [`UseBeforeBind`](EvaluationError::UseBeforeBind) if a [variable
///   reference](crate::ast::Variable) appears lexically before the
///   [binding](crate::ast::Binding) that introduces its name.
/// * [`OptimizationFailed`](EvaluationError::OptimizationFailed) if the
///   function could not be optimized.
/// * [`BadArity`](EvaluationError::BadArity) if the number of arguments
///   provided disagrees with the number of formal parameters in the function
///   signature.
/// * [`UnrecognizedExternal`](EvaluationError::UnrecognizedExternal) if an
///   external variable is not recognized.
///
/// # Examples
/// Roll one standard six-sided die:
///
/// ```rust
/// use xdy::evaluate;
/// use rand::rng;
///
/// let result = evaluate("1D6", vec![], vec![], &mut rng()).unwrap();
/// assert!(1 <= result.result && result.result <= 6);
/// assert!(result.records.len() == 1);
/// assert!(result.records[0].dice.len() == 1);
/// assert!(1 <= result.records[0].dice[0].value && result.records[0].dice[0].value <= 6);
/// ```
///
/// Roll a variable number of dice, using an argument named `x` to supply the
/// number of dice to roll:
///
/// ```rust
/// use xdy::evaluate;
/// use rand::rng;
///
/// let result =
///     evaluate("{x}: {x}D6", vec![3], vec![], &mut rng()).unwrap();
/// assert!(3 <= result.result && result.result <= 18);
/// assert!(result.records.len() == 1);
/// assert!(result.records[0].dice.len() == 3);
/// assert!(1 <= result.records[0].dice[0].value && result.records[0].dice[0].value <= 6);
/// assert!(1 <= result.records[0].dice[1].value && result.records[0].dice[1].value <= 6);
/// assert!(1 <= result.records[0].dice[2].value && result.records[0].dice[2].value <= 6);
/// ```
///
/// Roll a variable number of dice, using an external variable named `x` to
/// supply the number of dice to roll:
///
/// ```rust
/// use xdy::evaluate;
/// use rand::rng;
///
/// let result =
///     evaluate("{x}D6", vec![], vec![("x", 3)], &mut rng()).unwrap();
/// assert!(3 <= result.result && result.result <= 18);
/// assert!(result.records.len() == 1);
/// assert!(result.records[0].dice.len() == 3);
/// assert!(1 <= result.records[0].dice[0].value && result.records[0].dice[0].value <= 6);
/// assert!(1 <= result.records[0].dice[1].value && result.records[0].dice[1].value <= 6);
/// assert!(1 <= result.records[0].dice[2].value && result.records[0].dice[2].value <= 6);
/// ```
///
/// Evaluate an arithmetic expression involving different types of dice:
///
/// ```rust
/// use xdy::evaluate;
/// use rand::rng;
///
/// let result = evaluate("1D6 + 2D8 - 1D10", vec![], vec![], &mut rng()).unwrap();
/// assert!(-7 <= result.result && result.result <= 21);
/// assert!(result.records.len() == 3);
/// assert!(result.records[0].dice.len() == 1);
/// assert!(result.records[1].dice.len() == 2);
/// assert!(result.records[2].dice.len() == 1);
/// assert!(1 <= result.records[0].dice[0].value && result.records[0].dice[0].value <= 6);
/// assert!(1 <= result.records[1].dice[0].value && result.records[1].dice[0].value <= 8);
/// assert!(1 <= result.records[1].dice[1].value && result.records[1].dice[1].value <= 8);
/// assert!(1 <= result.records[2].dice[0].value && result.records[2].dice[0].value <= 10);
/// ```
pub fn evaluate<'src, 'env, 'rng, R>(
	source: &'src str,
	args: impl IntoIterator<Item = i32>,
	environment: impl IntoIterator<Item = (&'env str, i32)>,
	rng: &'rng mut R
) -> Result<Evaluation, EvaluationError<'src>>
where
	R: rand::Rng + ?Sized,
	'env: 'src
{
	let function = compile(source)?;
	let mut evaluator = Evaluator::new(function);
	for (name, value) in environment
	{
		evaluator.bind(name, value)?;
	}
	evaluator.evaluate(args, rng)
}
