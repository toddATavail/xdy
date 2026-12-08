//! # Catalog
//!
//! Every [message](Message) that `xDy` may show a person, each a public
//! constant whose name says what it reports, gathered into [`CATALOG`] so that
//! a host may enumerate them to translate. The [module documentation](super)
//! explains templates and how a host renders them; the ids and placeholders
//! here are public API, held to semantic versioning.

use super::Message;
#[cfg(doc)]
use crate::diagnostics::DiagnosticKind;

/// Declare the messages of the catalog: for each, a documented constant, and
/// an entry of [`CATALOG`], so that no message can be declared without being
/// enumerated.
macro_rules! catalog {
	(
		$(
			$(#[$attribute:meta])*
			$name:ident = $id:literal => $template:literal;
		)*
	) => {
		$(
			$(#[$attribute])*
			pub const $name: Message = Message {
				id: $id,
				template: $template
			};
		)*

		/// Every message of the catalog, in the order declared.
		pub const CATALOG: &[&Message] = &[$(&$name),*];
	};
}

catalog! {
	// Shared phrases.

	/// A span of source text, as byte offsets: `3..5`.
	SPAN = "xdy-span" => "«start: Number»..«end: Number»";

	// Compilation and evaluation errors.

	/// A formal parameter declared twice: `{x}, {x}: {x}`.
	DUPLICATE_PARAMETER = "xdy-duplicate-parameter" =>
		"duplicate parameter '«name: Code»' at «duplicate: Phrase» (first \
		 declared at «first: Phrase»)";

	/// A local binding whose name a formal parameter declares:
	/// `{x}: {x}@(1D6)`.
	BINDING_COLLIDES_WITH_PARAMETER = "xdy-binding-collides-with-parameter" =>
		"local binding '«name: Code»' at «binding: Phrase» collides with \
		 formal parameter declared at «parameter: Phrase»";

	/// A name bound twice: `{x}@(1D6) + {x}@(1D8)`.
	DUPLICATE_BINDING = "xdy-duplicate-binding" =>
		"duplicate local binding '«name: Code»' at «duplicate: Phrase» (first \
		 bound at «first: Phrase»)";

	/// A reference to a local binding before the binding: `{x} + {x}@(1D6)`.
	USE_BEFORE_BIND = "xdy-use-before-bind" =>
		"reference to '«name: Code»' at «reference: Phrase» precedes its \
		 binding at «binding: Phrase»";

	/// The optimizer failed to optimize a function.
	OPTIMIZATION_FAILED = "xdy-optimization-failed" => "optimization failed";

	/// A function applied to the wrong number of arguments: `{x}: 1D{x}`
	/// applied to none.
	BAD_ARITY = "xdy-bad-arity" =>
		"expected «expected: Number» arguments but received «given: Number»";

	/// An external variable that the environment does not bind: `1D{x}`
	/// evaluated where nothing binds `x`.
	UNRECOGNIZED_EXTERNAL = "xdy-unrecognized-external" =>
		"unrecognized external variable: «name: Code»";

	/// A roll of more dice than its budget allows: `1000D6` evaluated within a
	/// budget of `100`.
	DICE_BUDGET_EXHAUSTED = "xdy-dice-budget-exhausted" =>
		"dice budget exhausted: a roll of «requested: Number» dice exceeds the \
		 «remaining: Number» remaining after «consumed: Number» rolled";

	// Function errors.

	/// An error of one instruction of a function, prefixed by its index:
	/// `instruction 3: the function has no return`.
	AT_INSTRUCTION = "xdy-at-instruction" =>
		"instruction «instruction: Number»: «error: Phrase»";

	/// A variable whose name is not canonical:
	/// ``variable @0 is named `x `, which is not canonical``.
	NON_CANONICAL_NAME = "xdy-non-canonical-name" =>
		"variable «variable: Code» is named `«name: Code»`, which is not \
		 canonical";

	/// Two variables of one name:
	/// ``variables @0 and @1 are both named `x` (names must be distinct)``.
	DUPLICATE_NAME = "xdy-duplicate-name" =>
		"variables «first: Code» and «second: Code» are both named \
		 `«name: Code»` (names must be distinct)";

	/// Too few registers for the variables:
	/// `r#1 registers cannot hold the 2 parameters and external variables`.
	INSUFFICIENT_REGISTER_COUNT = "xdy-insufficient-register-count" =>
		"«registers: Code» registers cannot hold the «required: Number» \
		 parameters and external variables";

	/// A register beyond the register count:
	/// `register @3 exceeds declared register count r#2`.
	REGISTER_OUT_OF_BOUNDS = "xdy-register-out-of-bounds" =>
		"register «register: Code» exceeds declared register count \
		 «registers: Code»";

	/// A rolling record beyond the rolling record count:
	/// `rolling record ⚅3 exceeds declared rolling record count ⚅#2`.
	ROLLING_RECORD_OUT_OF_BOUNDS = "xdy-rolling-record-out-of-bounds" =>
		"rolling record «record: Code» exceeds declared rolling record count \
		 «records: Code»";

	/// Custom dice without faces.
	FACELESS_CUSTOM_DICE = "xdy-faceless-custom-dice" =>
		"custom dice must have at least one face";

	/// A rolling record where a value must stand.
	UNEXPECTED_ROLLING_RECORD_OPERAND =
		"xdy-unexpected-rolling-record-operand" =>
		"rolling record operand is not permitted here";

	/// A function without a return.
	MISSING_RETURN = "xdy-missing-return" => "the function has no return";

	/// A return before the last instruction.
	EARLY_RETURN = "xdy-early-return" =>
		"return is not the last instruction (a function ends with its only \
		 return)";

	/// A register that no instruction mentions:
	/// `register @2 is declared by r#3 but is never referenced ...`.
	REGISTER_GAP = "xdy-register-gap" =>
		"register «register: Code» is declared by «registers: Code» but is \
		 never referenced (no gaps are permitted in the register file)";

	/// A rolling record that no instruction mentions:
	/// `rolling record ⚅1 is declared by ⚅#2 but is never referenced ...`.
	ROLLING_RECORD_GAP = "xdy-rolling-record-gap" =>
		"rolling record «record: Code» is declared by «records: Code» but is \
		 never referenced (no gaps are permitted in the rolling record file)";

	// Assembly errors.

	/// An error of assembly, located by line, column, and byte offset:
	/// `assembly error at line 1, column 5 (byte 4): ...`.
	ASSEMBLY_ERROR = "xdy-assembly-error" =>
		"assembly error at line «line: Number», column «column: Number» (byte \
		 «offset: Number»): «error: Phrase»";

	/// Malformed assembly, by the combinator that rejected it and the token
	/// where it did: ``syntax error (nom::Tag near `x`)``.
	ASSEMBLY_SYNTAX = "xdy-assembly-syntax" =>
		"syntax error («combinator: Code» near `«near: Code»`)";

	/// A parameter numbered out of order:
	/// ``parameter `x` has index 1 but appears in position 0; ...``.
	NON_CONTIGUOUS_PARAMETER = "xdy-non-contiguous-parameter" =>
		"parameter `«name: Code»` has index «index: Number» but appears in \
		 position «position: Number»; parameters must be contiguous from \
		 «first: Code»";

	/// An external variable numbered out of order:
	/// ``external `y` has index 3 but expected @1 ...``.
	NON_CONTIGUOUS_EXTERNAL = "xdy-non-contiguous-external" =>
		"external `«name: Code»` has index «index: Number» but expected \
		 «expected: Code» (externs must be contiguous, starting at \
		 «first: Code»)";

	/// A drop, keep, reroll, or explode whose destination and source differ:
	/// ``drop lowest destination ⚅0 disagrees with its `from` source ⚅1``.
	SOURCE_MISMATCH = "xdy-source-mismatch" =>
		"«verb: Code» destination «destination: Code» disagrees with its \
		 `«from: Code»` source «source: Code»";

	// Kinds of diagnostics.

	/// An opening delimiter without its close: ``unclosed `(` ``.
	KIND_UNCLOSED_DELIMITER = "xdy-kind-unclosed-delimiter" =>
		"unclosed `«opener: Code»`";

	/// A delimited construct without its contents:
	/// ``missing expression in `(` ``.
	KIND_MISSING_EXPRESSION = "xdy-kind-missing-expression" =>
		"missing expression in `«opener: Code»`";

	/// An operator without its right operand:
	/// ``missing right operand of `+` ``.
	KIND_MISSING_RIGHT_OPERAND = "xdy-kind-missing-right-operand" =>
		"missing right operand of `«operator: Code»`";

	/// An operator without its left operand: ``missing left operand of `*` ``.
	KIND_MISSING_LEFT_OPERAND = "xdy-kind-missing-left-operand" =>
		"missing left operand of `«operator: Code»`";

	/// A missing token: ``missing `times` ``.
	KIND_MISSING_TOKEN = "xdy-kind-missing-token" => "missing `«token: Code»`";

	/// A token that should not trail: ``trailing `,` ``.
	KIND_TRAILING_TOKEN = "xdy-kind-trailing-token" =>
		"trailing `«token: Code»`";

	/// A call of a function that does not exist: ``unknown function `max` ``.
	KIND_UNKNOWN_FUNCTION = "xdy-kind-unknown-function" =>
		"unknown function `«name: Code»`";

	/// A formal parameter declared twice: ``duplicate parameter `x` ``.
	KIND_DUPLICATE_PARAMETER = "xdy-kind-duplicate-parameter" =>
		"duplicate parameter `«name: Code»`";

	/// A local binding whose name a formal parameter declares:
	/// ``local binding `x` collides with formal parameter``.
	KIND_BINDING_COLLIDES_WITH_PARAMETER =
		"xdy-kind-binding-collides-with-parameter" =>
		"local binding `«name: Code»` collides with formal parameter";

	/// A name bound twice: ``duplicate local binding `x` ``.
	KIND_DUPLICATE_BINDING = "xdy-kind-duplicate-binding" =>
		"duplicate local binding `«name: Code»`";

	/// A reference before its binding:
	/// ``reference to `x` precedes its binding``.
	KIND_USE_BEFORE_BIND = "xdy-kind-use-before-bind" =>
		"reference to `«name: Code»` precedes its binding";

	/// The kind of the diagnostic [`DiagnosticKind::BareIdentifier`]:
	/// `bare identifier`.
	KIND_BARE_IDENTIFIER = "xdy-kind-bare-identifier" => "bare identifier";

	/// The kind of the diagnostic [`DiagnosticKind::ReservedName`]:
	/// `reserved name`.
	KIND_RESERVED_NAME = "xdy-kind-reserved-name" => "reserved name";

	/// The kind of the diagnostic [`DiagnosticKind::MissingDiceFaces`]:
	/// `missing dice faces`.
	KIND_MISSING_DICE_FACES = "xdy-kind-missing-dice-faces" =>
		"missing dice faces";

	/// The kind of the diagnostic [`DiagnosticKind::DanglingSign`]:
	/// `dangling sign`.
	KIND_DANGLING_SIGN = "xdy-kind-dangling-sign" => "dangling sign";

	/// The kind of the diagnostic [`DiagnosticKind::IncompleteDropClause`]:
	/// `incomplete drop clause`.
	KIND_INCOMPLETE_DROP_CLAUSE = "xdy-kind-incomplete-drop-clause" =>
		"incomplete drop clause";

	/// The kind of the diagnostic [`DiagnosticKind::MisplacedDropClause`]:
	/// `misplaced drop clause`.
	KIND_MISPLACED_DROP_CLAUSE = "xdy-kind-misplaced-drop-clause" =>
		"misplaced drop clause";

	/// The kind of the diagnostic [`DiagnosticKind::IncompleteKeepClause`]:
	/// `incomplete keep clause`.
	KIND_INCOMPLETE_KEEP_CLAUSE = "xdy-kind-incomplete-keep-clause" =>
		"incomplete keep clause";

	/// The kind of the diagnostic [`DiagnosticKind::MisplacedKeepClause`]:
	/// `misplaced keep clause`.
	KIND_MISPLACED_KEEP_CLAUSE = "xdy-kind-misplaced-keep-clause" =>
		"misplaced keep clause";

	/// The kind of the diagnostic [`DiagnosticKind::MisplacedRerollClause`]:
	/// `misplaced reroll clause`.
	KIND_MISPLACED_REROLL_CLAUSE = "xdy-kind-misplaced-reroll-clause" =>
		"misplaced reroll clause";

	/// The kind of the diagnostic [`DiagnosticKind::MissingRerollPredicate`]:
	/// `missing reroll predicate`.
	KIND_MISSING_REROLL_PREDICATE = "xdy-kind-missing-reroll-predicate" =>
		"missing reroll predicate";

	/// The kind of the diagnostic [`DiagnosticKind::MissingRerollThreshold`]:
	/// `missing reroll threshold`.
	KIND_MISSING_REROLL_THRESHOLD = "xdy-kind-missing-reroll-threshold" =>
		"missing reroll threshold";

	/// The kind of the diagnostic [`DiagnosticKind::MissingRerollRangeStart`]:
	/// `missing reroll range start`.
	KIND_MISSING_REROLL_RANGE_START = "xdy-kind-missing-reroll-range-start" =>
		"missing reroll range start";

	/// The kind of the diagnostic
	/// [`DiagnosticKind::MissingRerollRangeOperator`]:
	/// `missing reroll range operator`.
	KIND_MISSING_REROLL_RANGE_OPERATOR =
		"xdy-kind-missing-reroll-range-operator" =>
		"missing reroll range operator";

	/// The kind of the diagnostic [`DiagnosticKind::MissingRerollRangeEnd`]:
	/// `missing reroll range end`.
	KIND_MISSING_REROLL_RANGE_END = "xdy-kind-missing-reroll-range-end" =>
		"missing reroll range end";

	/// The kind of the diagnostic [`DiagnosticKind::MisplacedExplodeClause`]:
	/// `misplaced explode clause`.
	KIND_MISPLACED_EXPLODE_CLAUSE = "xdy-kind-misplaced-explode-clause" =>
		"misplaced explode clause";

	/// The kind of the diagnostic [`DiagnosticKind::MissingExplodePredicate`]:
	/// `missing explode predicate`.
	KIND_MISSING_EXPLODE_PREDICATE = "xdy-kind-missing-explode-predicate" =>
		"missing explode predicate";

	/// The kind of the diagnostic [`DiagnosticKind::MissingExplodeThreshold`]:
	/// `missing explode threshold`.
	KIND_MISSING_EXPLODE_THRESHOLD = "xdy-kind-missing-explode-threshold" =>
		"missing explode threshold";

	/// The kind of the diagnostic [`DiagnosticKind::MissingExplodeRangeStart`]:
	/// `missing explode range start`.
	KIND_MISSING_EXPLODE_RANGE_START = "xdy-kind-missing-explode-range-start" =>
		"missing explode range start";

	/// The kind of the diagnostic
	/// [`DiagnosticKind::MissingExplodeRangeOperator`]:
	/// `missing explode range operator`.
	KIND_MISSING_EXPLODE_RANGE_OPERATOR =
		"xdy-kind-missing-explode-range-operator" =>
		"missing explode range operator";

	/// The kind of the diagnostic [`DiagnosticKind::MissingExplodeRangeEnd`]:
	/// `missing explode range end`.
	KIND_MISSING_EXPLODE_RANGE_END = "xdy-kind-missing-explode-range-end" =>
		"missing explode range end";

	/// The kind of the diagnostic [`DiagnosticKind::LoneArgument`]:
	/// `lone argument`.
	KIND_LONE_ARGUMENT = "xdy-kind-lone-argument" => "lone argument";

	/// The kind of the diagnostic [`DiagnosticKind::UngroupedCall`]:
	/// `ungrouped call`.
	KIND_UNGROUPED_CALL = "xdy-kind-ungrouped-call" => "ungrouped call";

	/// The kind of the diagnostic
	/// [`DiagnosticKind::IncompleteParameterDefinition`]:
	/// `incomplete parameter definition`.
	KIND_INCOMPLETE_PARAMETER_DEFINITION =
		"xdy-kind-incomplete-parameter-definition" =>
		"incomplete parameter definition";

	/// The kind of the diagnostic [`DiagnosticKind::MissingParameter`]:
	/// `missing parameter`.
	KIND_MISSING_PARAMETER = "xdy-kind-missing-parameter" =>
		"missing parameter";

	/// The kind of the diagnostic [`DiagnosticKind::TrailingInput`]:
	/// `trailing input`.
	KIND_TRAILING_INPUT = "xdy-kind-trailing-input" => "trailing input";

	/// The kind of the diagnostic [`DiagnosticKind::EmptyExpression`]:
	/// `empty expression`.
	KIND_EMPTY_EXPRESSION = "xdy-kind-empty-expression" => "empty expression";

	/// The kind of the diagnostic [`DiagnosticKind::UnexpectedToken`]:
	/// `unexpected token`.
	KIND_UNEXPECTED_TOKEN = "xdy-kind-unexpected-token" => "unexpected token";

	/// The kind of the diagnostic [`DiagnosticKind::UnexpectedEof`]:
	/// `unexpected end of input`.
	KIND_UNEXPECTED_EOF = "xdy-kind-unexpected-eof" =>
		"unexpected end of input";

	// Placeholders of suggested fixes.

	/// A valid kind of source text for a placeholder, shown as written:
	/// `{variable}`.
	VALID_KIND_CODE = "xdy-valid-kind-code" => "«code: Code»";

	/// Digits, as the valid kind of a placeholder after a sign.
	VALID_KIND_DIGITS = "xdy-valid-kind-digits" => "digits";

	/// A comparison, as a valid kind of predicate: `= 1`.
	VALID_KIND_COMPARISON = "xdy-valid-kind-comparison" => "comparison";

	/// A list, as a valid kind of predicate: `in [1, 2]`.
	VALID_KIND_LIST = "xdy-valid-kind-list" => "list";

	/// A range, as a valid kind of predicate: `in 1..=3`.
	VALID_KIND_RANGE = "xdy-valid-kind-range" => "range";

	// Messages, labels, and fixes of the doctor.

	/// The fix that braces the part of a bare word before its `d`:
	/// ``wrap `x` in braces``.
	FIX_WRAP_IN_BRACES = "xdy-fix-wrap-in-braces" =>
		"wrap `«name: Code»` in braces";

	/// The fix that braces a bare word as a formal parameter:
	/// ``use `x` as a parameter name``.
	FIX_USE_AS_PARAMETER_NAME = "xdy-fix-use-as-parameter-name" =>
		"use `«name: Code»` as a parameter name";

	/// The fix that braces a bare word as a local binding:
	/// ``use `x` as a binding name``.
	FIX_USE_AS_BINDING_NAME = "xdy-fix-use-as-binding-name" =>
		"use `«name: Code»` as a binding name";

	/// The fix that braces a bare word as a variable:
	/// ``use `x` as a variable name``.
	FIX_USE_AS_VARIABLE_NAME = "xdy-fix-use-as-variable-name" =>
		"use `«name: Code»` as a variable name";

	/// A bare word where a formal parameter stands: `x, y: {x}`.
	BARE_PARAMETER = "xdy-bare-parameter" =>
		"bare identifier `«name: Code»` is not valid here; parameters must be \
		 wrapped in `«braces: Code»`";

	/// A bare word where the name of a local binding stands: `x@(3D6)`.
	BARE_BINDING = "xdy-bare-binding" =>
		"bare identifier `«name: Code»` is not valid here; bindings must be \
		 wrapped in `«braces: Code»`";

	/// A bare word where a variable stands: `1D6 + x`.
	BARE_VARIABLE = "xdy-bare-variable" =>
		"bare identifier `«name: Code»` is not valid here; variables must be \
		 wrapped in `«braces: Code»`";

	/// The fix that completes a parameter definition.
	FIX_COMPLETE_PARAMETERS = "xdy-fix-complete-parameters" =>
		"complete parameter definition";


	/// Formal parameters without their `:` and body: `{x}, {y}`.
	EXPECTED_PARAMETERS_BODY = "xdy-expected-parameters-body" =>
		"expected `«colon: Code»` and expression body after parameters";

	/// Input after a complete expression: `1D6 )`.
	UNEXPECTED_AFTER_EXPRESSION = "xdy-unexpected-after-expression" =>
		"unexpected `«token: Code»` after expression";

	/// The fix that removes trailing input.
	FIX_REMOVE_TRAILING_INPUT = "xdy-fix-remove-trailing-input" =>
		"remove trailing input";

	/// An expression, as what a fix supplies or a placeholder holds.
	PHRASE_EXPRESSION = "xdy-phrase-expression" => "expression";

	/// The start of a range, as what a fix supplies: `[`.
	PHRASE_RANGE_START = "xdy-phrase-range-start" => "range start";

	/// Both ends of a range, as what a fix supplies.
	PHRASE_RANGE_START_AND_END = "xdy-phrase-range-start-and-end" =>
		"range start and end";

	/// The end of a range, as what a fix supplies.
	PHRASE_RANGE_END = "xdy-phrase-range-end" => "range end";

	/// A face of custom dice, as what a fix supplies.
	PHRASE_FACE_VALUE = "xdy-phrase-face-value" => "face value";

	/// One argument of a call, as what a fix supplies.
	PHRASE_ARGUMENT = "xdy-phrase-argument" => "argument";

	/// The arguments of a call, as what a fix supplies.
	PHRASE_ARGUMENTS = "xdy-phrase-arguments" => "arguments";

	/// The second argument of a call, as what a fix supplies.
	PHRASE_SECOND_ARGUMENT = "xdy-phrase-second-argument" => "second argument";

	/// The fix that supplies the contents of a construct and its closing
	/// delimiter: ``insert expression and `)` ``.
	FIX_INSERT_AND_CLOSE = "xdy-fix-insert-and-close" =>
		"insert «what: Phrase» and `«closer: Code»`";

	/// A delimiter that nothing closes: ``expected `)` to close `(` ``.
	EXPECTED_CLOSER = "xdy-expected-closer" =>
		"expected `«closer: Code»` to close `«opener: Code»`";

	/// A construct without its contents: ``expected expression before `)` ``.
	EXPECTED_BEFORE = "xdy-expected-before" =>
		"expected «what: Phrase» before `«next: Code»`";

	/// The fix that inserts something missing: `insert expression`.
	FIX_INSERT = "xdy-fix-insert" => "insert «what: Phrase»";

	/// The fix that inserts a token: ``insert `)` ``.
	FIX_INSERT_TOKEN = "xdy-fix-insert-token" => "insert `«token: Code»`";

	/// The fix that inserts a token before another: ``insert `}` before `-` ``.
	FIX_INSERT_TOKEN_BEFORE = "xdy-fix-insert-token-before" =>
		"insert `«token: Code»` before `«before: Code»`";

	/// An operand, as what a placeholder of a fix holds.
	PHRASE_OPERAND = "xdy-phrase-operand" => "operand";

	/// A face count, as what a fix supplies: the `6` of `3D6`.
	PHRASE_FACE_COUNT = "xdy-phrase-face-count" => "face count";

	/// An operator without its right operand: ``expected operand after `+` ``.
	EXPECTED_OPERAND_AFTER = "xdy-expected-operand-after" =>
		"expected operand after `«operator: Code»`";

	/// The fix that inserts a right operand: ``insert operand after `+` ``.
	FIX_INSERT_OPERAND_AFTER = "xdy-fix-insert-operand-after" =>
		"insert operand after `«operator: Code»`";

	/// An operator without its left operand: ``expected operand before `*` ``.
	EXPECTED_OPERAND_BEFORE = "xdy-expected-operand-before" =>
		"expected operand before `«operator: Code»`";

	/// The fix that inserts a left operand: ``insert operand before `*` ``.
	FIX_INSERT_OPERAND_BEFORE = "xdy-fix-insert-operand-before" =>
		"insert operand before `«operator: Code»`";

	/// The fix that removes a token: ``remove `+` ``.
	FIX_REMOVE_TOKEN = "xdy-fix-remove-token" => "remove `«token: Code»`";

	/// A comma of the formal parameters without a parameter after it:
	/// `{x}, : {x}`.
	EXPECTED_PARAMETER_AFTER = "xdy-expected-parameter-after" =>
		"expected a formal parameter after `«comma: Code»`";

	/// A dice operator without faces: ``expected face count after `D` ``.
	EXPECTED_FACE_COUNT_AFTER = "xdy-expected-face-count-after" =>
		"expected face count after `«operator: Code»`";

	/// A sign without digits: ``expected digits after `-` ``.
	EXPECTED_DIGITS_AFTER = "xdy-expected-digits-after" =>
		"expected digits after `«sign: Code»`";

	/// A clause that follows no dice expression:
	/// ``drop` must follow a dice expression``, as in `1 + drop lowest`.
	VERB_MUST_FOLLOW_DICE = "xdy-verb-must-follow-dice" =>
		"`«verb: Code»` must follow a dice expression";

	/// The fix that inserts faces before a `drop` whose `d` the parser read as
	/// the dice operator: ``insert dice faces before `drop` ``.
	FIX_INSERT_FACES_BEFORE = "xdy-fix-insert-faces-before" =>
		"insert dice faces before `«verb: Code»`";

	/// The fix that inserts a dice operator and faces after a count:
	/// ``insert a dice operator and faces before `keep` ``.
	FIX_INSERT_OPERATOR_AND_FACES_BEFORE =
		"xdy-fix-insert-operator-and-faces-before" =>
		"insert a dice operator and faces before `«verb: Code»`";

	/// The fix that inserts a dice expression before a clause:
	/// ``insert a dice expression before `drop` ``.
	FIX_INSERT_DICE_BEFORE = "xdy-fix-insert-dice-before" =>
		"insert a dice expression before `«verb: Code»`";

	/// A drop or keep without its direction:
	/// ``expected `lowest` or `highest` after `drop` ``.
	EXPECTED_DIRECTION_AFTER = "xdy-expected-direction-after" =>
		"expected `«lowest: Code»` or `«highest: Code»` after `«verb: Code»`";

	/// The fix that inserts the direction of a drop clause.
	FIX_INSERT_DROP_DIRECTION = "xdy-fix-insert-drop-direction" =>
		"insert drop direction";

	/// The fix that inserts the direction of a keep clause.
	FIX_INSERT_KEEP_DIRECTION = "xdy-fix-insert-keep-direction" =>
		"insert keep direction";

	/// The direction of a drop or keep, as what a placeholder holds.
	PHRASE_DIRECTION = "xdy-phrase-direction" => "direction";

	/// A reroll or explode without its predicate:
	/// ``expected a comparator or `in` after `reroll` ``.
	EXPECTED_PREDICATE_AFTER = "xdy-expected-predicate-after" =>
		"expected a comparator or `«in_keyword: Code»` after `«verb: Code»`";

	/// The fix that inserts the predicate of a reroll clause.
	FIX_INSERT_REROLL_PREDICATE = "xdy-fix-insert-reroll-predicate" =>
		"insert reroll predicate";

	/// The fix that inserts the predicate of an explode clause.
	FIX_INSERT_EXPLODE_PREDICATE = "xdy-fix-insert-explode-predicate" =>
		"insert explode predicate";

	/// A predicate, as what a placeholder holds: `= 1`.
	PHRASE_PREDICATE = "xdy-phrase-predicate" => "predicate";

	/// A threshold, as what a fix supplies: the `1` of `= 1`.
	PHRASE_THRESHOLD = "xdy-phrase-threshold" => "threshold";

	/// The operator of a range, as what a fix supplies: `..=`.
	PHRASE_RANGE_OPERATOR = "xdy-phrase-range-operator" => "range operator";

	/// A missing threshold: `1D6 reroll`.
	EXPECTED_THRESHOLD = "xdy-expected-threshold" => "expected a threshold";

	/// A comparator without its threshold: ``expected a threshold after `=` ``.
	EXPECTED_THRESHOLD_AFTER = "xdy-expected-threshold-after" =>
		"expected a threshold after `«after: Code»`";

	/// A missing list or range of a predicate.
	EXPECTED_LIST_OR_RANGE = "xdy-expected-list-or-range" =>
		"expected a list or a range";

	/// An `in` without its list or range:
	/// ``expected a list or a range after `in` ``.
	EXPECTED_LIST_OR_RANGE_AFTER = "xdy-expected-list-or-range-after" =>
		"expected a list or a range after `«after: Code»`";

	/// A range of a predicate without its end.
	EXPECTED_RANGE_END = "xdy-expected-range-end" =>
		"expected the end of the range";

	/// A range operator without the end of its range:
	/// ``expected the end of the range after `..=` ``.
	EXPECTED_RANGE_END_AFTER = "xdy-expected-range-end-after" =>
		"expected the end of the range after `«after: Code»`";

	/// The start of a range of a predicate without its operator:
	/// ``expected `..` or `..=` after the start of the range``.
	EXPECTED_RANGE_OPERATOR = "xdy-expected-range-operator" =>
		"expected `«half_open: Code»` or `«inclusive: Code»` after the start \
		 of the range";

	/// A count without `time` or `times`: ``expected `times` after the count``.
	EXPECTED_TIMES_AFTER_COUNT = "xdy-expected-times-after-count" =>
		"expected `«word: Code»` after the count";

	/// An unlimited count without `time` or `times`:
	/// ``expected `times` after `∞` ``.
	EXPECTED_TIMES_AFTER = "xdy-expected-times-after" =>
		"expected `«word: Code»` after `«after: Code»`";

	/// A call of a function that the language spells otherwise:
	/// ``unknown function `max`; use `highest` ``.
	UNKNOWN_FUNCTION = "xdy-unknown-function" =>
		"unknown function `«name: Code»`; use `«keyword: Code»`";

	/// The fix that replaces one token with another:
	/// ``replace `max` with `highest` ``.
	FIX_REPLACE = "xdy-fix-replace" =>
		"replace `«old: Code»` with `«new: Code»`";

	/// The fix that keeps the highest die of the lone argument of `highest`.
	FIX_KEEP_HIGHEST_DIE = "xdy-fix-keep-highest-die" => "keep the highest die";

	/// The fix that keeps the lowest die of the lone argument of `lowest`.
	FIX_KEEP_LOWEST_DIE = "xdy-fix-keep-lowest-die" => "keep the lowest die";

	/// The fix that replaces a call with its lone argument.
	FIX_ARGUMENT_ALONE = "xdy-fix-argument-alone" => "use the argument alone";

	/// The fix that replaces a call with its lone argument, grouped.
	FIX_ARGUMENT_ALONE_GROUPED = "xdy-fix-argument-alone-grouped" =>
		"use the argument alone, grouped";

	/// The fix that inserts a second argument of a call.
	FIX_INSERT_SECOND_ARGUMENT = "xdy-fix-insert-second-argument" =>
		"insert a second argument";

	/// A call of one argument:
	/// ``highest` needs two or more arguments, but has only one``, as in
	/// `highest(4D6)`.
	LONE_ARGUMENT = "xdy-lone-argument" =>
		"`«keyword: Code»` needs two or more arguments, but has only one";

	/// Two arguments without a comma between them:
	/// ``expected `,` before `2` ``.
	EXPECTED_COMMA_BEFORE = "xdy-expected-comma-before" =>
		"expected `«comma: Code»` before `«token: Code»`";

	/// A comma after the last argument of a call: `highest(1, 2,)`.
	EXPECTED_ANOTHER_ARGUMENT = "xdy-expected-another-argument" =>
		"expected another argument after `«comma: Code»`";

	/// A comma after the last value of a list: `3D[1, 2,]`.
	EXPECTED_ANOTHER_VALUE = "xdy-expected-another-value" =>
		"expected another value after `«comma: Code»`";

	/// A call that must be grouped where it stands:
	/// ``a call of `highest` must be grouped as a dice count``, as in
	/// `highest(1, 2)D6`.
	UNGROUPED_CALL = "xdy-ungrouped-call" =>
		"a call of `«name: Code»` must be grouped as «what: Phrase»";

	/// The fix that groups a call.
	FIX_GROUP_CALL = "xdy-fix-group-call" => "enclose the call in parentheses";

	/// Where a call must be grouped: `a dice count`.
	PHRASE_DICE_COUNT = "xdy-phrase-dice-count" => "a dice count";

	/// Where a call must be grouped: `the faces of dice`.
	PHRASE_FACES_OF_DICE = "xdy-phrase-faces-of-dice" => "the faces of dice";

	/// Where a call must be grouped: `the count of a drop clause`.
	PHRASE_DROP_COUNT = "xdy-phrase-drop-count" => "the count of a drop clause";

	/// Where a call must be grouped: `the count of a keep clause`.
	PHRASE_KEEP_COUNT = "xdy-phrase-keep-count" => "the count of a keep clause";

	/// Where a call must be grouped: `a reroll threshold`.
	PHRASE_REROLL_THRESHOLD = "xdy-phrase-reroll-threshold" =>
		"a reroll threshold";

	/// Where a call must be grouped: `an explode threshold`.
	PHRASE_EXPLODE_THRESHOLD = "xdy-phrase-explode-threshold" =>
		"an explode threshold";

	/// Where a call must be grouped: `the start of a reroll range`.
	PHRASE_REROLL_RANGE_START = "xdy-phrase-reroll-range-start" =>
		"the start of a reroll range";

	/// Where a call must be grouped: `the start of an explode range`.
	PHRASE_EXPLODE_RANGE_START = "xdy-phrase-explode-range-start" =>
		"the start of an explode range";

	/// Where a call must be grouped: `the end of a reroll range`.
	PHRASE_REROLL_RANGE_END = "xdy-phrase-reroll-range-end" =>
		"the end of a reroll range";

	/// Where a call must be grouped: `the end of an explode range`.
	PHRASE_EXPLODE_RANGE_END = "xdy-phrase-explode-range-end" =>
		"the end of an explode range";

	/// Where a call must be grouped: `the count of a reroll limit`.
	PHRASE_REROLL_LIMIT_COUNT = "xdy-phrase-reroll-limit-count" =>
		"the count of a reroll limit";

	/// Where a call must be grouped: `the count of an explode limit`.
	PHRASE_EXPLODE_LIMIT_COUNT = "xdy-phrase-explode-limit-count" =>
		"the count of an explode limit";

	/// A closing delimiter that nothing opened:
	/// ``unexpected `)` with no matching opener``.
	UNOPENED_CLOSER = "xdy-unopened-closer" =>
		"unexpected `«closer: Code»` with no matching opener";

	/// The fix that removes a closing delimiter that nothing opened:
	/// ``remove the unopened `)` ``.
	FIX_REMOVE_UNOPENED = "xdy-fix-remove-unopened" =>
		"remove the unopened `«closer: Code»`";

	/// A name that begins with `#`: `{#x}`.
	RESERVED_NAME = "xdy-reserved-name" =>
		"a name may not begin with `«hash: Code»`; braced text that begins \
		 with `«hash: Code»` is reserved";

	/// Whitespace other than spaces, tabs, and line breaks between tokens.
	STRAY_WHITESPACE = "xdy-stray-whitespace" =>
		"unexpected `«token: Code»`; only spaces, tabs, and line breaks may \
		 separate tokens";

	/// The fix that replaces stray whitespace with a space.
	FIX_REPLACE_WITH_SPACE = "xdy-fix-replace-with-space" =>
		"replace `«token: Code»` with a space";

	/// An empty source.
	EXPECTED_EXPRESSION = "xdy-expected-expression" => "expected expression";

	/// A local binding whose name a formal parameter declares:
	/// `{x}: {x}@(1D6)`.
	BINDING_SHADOWS_PARAMETER = "xdy-binding-shadows-parameter" =>
		"local binding `«name: Code»` collides with a formal parameter of the \
		 same name; bindings, parameters, and environment variables share one \
		 flat namespace per function";

	/// The label of the formal parameter that a local binding collides with.
	LABEL_DECLARED_AS_PARAMETER = "xdy-label-declared-as-parameter" =>
		"declared as a parameter here";

	/// The fix that renames a local binding: ``rename local binding to `x2` ``.
	FIX_RENAME_BINDING = "xdy-fix-rename-binding" =>
		"rename local binding to `«name: Code»`";

	/// A name bound twice: `{x}@(1D6) + {x}@(1D8)`.
	BINDING_BOUND_TWICE = "xdy-binding-bound-twice" =>
		"local binding `«name: Code»` is bound more than once; a function body \
		 provides a single flat namespace, so rebinding is not permitted";

	/// The label of the first binding of a name bound twice.
	LABEL_FIRST_BOUND = "xdy-label-first-bound" => "first bound here";

	/// The fix that renames a duplicate binding:
	/// ``rename duplicate binding to `x2` ``.
	FIX_RENAME_DUPLICATE_BINDING = "xdy-fix-rename-duplicate-binding" =>
		"rename duplicate binding to `«name: Code»`";

	/// A reference before its binding: `{x} + {x}@(1D6)`.
	REFERENCE_PRECEDES_BINDING = "xdy-reference-precedes-binding" =>
		"reference to `«name: Code»` precedes its binding; references to a \
		 local binding must lexically follow the binding site, including \
		 references inside the bound expression itself (self-reference is not \
		 permitted)";

	/// The label of the binding that a reference precedes.
	LABEL_BOUND = "xdy-label-bound" => "bound here";

	/// A formal parameter declared twice: `{x}, {x}: {x}`.
	PARAMETER_DECLARED_TWICE = "xdy-parameter-declared-twice" =>
		"parameter `«name: Code»` is declared more than once; review \
		 references to `«name: Code»` in the body — one may have meant a \
		 different parameter or an external variable";

	/// The label of the first declaration of a parameter declared twice.
	LABEL_FIRST_DECLARED = "xdy-label-first-declared" => "first declared here";

	/// The fix that renames a duplicate parameter:
	/// ``rename duplicate parameter to `x2` ``.
	FIX_RENAME_DUPLICATE_PARAMETER = "xdy-fix-rename-duplicate-parameter" =>
		"rename duplicate parameter to `«name: Code»`";

	// Parse errors.

	/// A parse error, located by line, column, and byte offset, then detailed:
	/// `Parse error @ 1:3 (byte 2): expected integer, but found end of input`.
	PARSE_ERROR = "xdy-parse-error" =>
		"Parse error @ «line: Number»:«column: Number» (byte \
		 «offset: Number»): «detail: Phrase»";

	/// What the parser expected, and what it found instead:
	/// `expected integer, but found end of input`.
	EXPECTED_BUT_FOUND = "xdy-expected-but-found" =>
		"expected «expected: Phrase», but found «found: Phrase»";

	/// What the parser found, where it expected nothing in particular:
	/// ``unexpected `)` ``.
	UNEXPECTED = "xdy-unexpected" => "unexpected «found: Phrase»";

	/// A token that the grammar does not admit where it stands:
	/// ``unexpected `)` ``.
	UNEXPECTED_TOKEN = "xdy-unexpected-token" => "unexpected `«token: Code»`";

	/// Source text, quoted: `` `(` ``.
	QUOTED_CODE = "xdy-quoted-code" => "`«code: Code»`";

	/// Two alternatives: ``integer or `(` ``.
	ALTERNATIVES_TWO = "xdy-alternatives-two" =>
		"«first: Phrase» or «second: Phrase»";

	/// The leading alternatives of three or more, joined: ``integer, `(` ``.
	ALTERNATIVES_JOIN = "xdy-alternatives-join" =>
		"«init: Phrase», «next: Phrase»";

	/// Three or more alternatives, the last joined to the rest:
	/// ``integer, `(`, or `{` ``.
	ALTERNATIVES_MANY = "xdy-alternatives-many" =>
		"«init: Phrase», or «last: Phrase»";

	/// The end of the input, as something found or expected.
	END_OF_INPUT = "xdy-end-of-input" => "end of input";

	/// An integer, as something expected.
	INTEGER = "xdy-integer" => "integer";

	/// A digit, as something expected after a sign.
	DIGIT = "xdy-digit" => "digit";

	/// A dice expression, as something expected: `3D6`.
	DICE_EXPRESSION = "xdy-dice-expression" => "dice expression";

	/// The definition of a formal parameter, as something expected: `{x}:`.
	PARAMETER_DEFINITION = "xdy-parameter-definition" => "parameter definition";

	/// A local binding, as something expected: `{x}@(3D6)`.
	BINDING = "xdy-binding" => "binding";

	/// A name between braces, as something expected.
	IDENTIFIER = "xdy-identifier" => "identifier";
}
