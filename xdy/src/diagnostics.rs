//! # Diagnostics
//!
//! Herein is the diagnostic layer for the `xDy` parser and
//! [validator](Validator). The [`diagnose`] function analyzes a source string
//! by parsing it once in the parser's recovery mode, which diagnoses and
//! repairs every syntactic error in turn; it runs the semantic validator
//! instead whenever the source parses cleanly. This produces structured
//! [`Diagnostic`]s with specific error kinds, source spans highlighting,
//! human-readable messages, secondary [related labels](RelatedLabel) for
//! cross-referenced positions, and suggested fixes — edits of the original
//! source, in the manner of an editor's quick fixes, with highlighted
//! placeholder regions for the defaults of ambiguous ones.
//!
//! # Architecture
//!
//! The diagnostic layer is a consumer of the parser's
//! [`ParseError`](crate::parser::ParseError) and the validator's
//! [`CompilationError`], not part of either. The [`compile`](crate::compile)
//! and [`compile_unoptimized`](crate::compile_unoptimized) functions continue
//! to deal in the typed errors directly; diagnostics are a separate concern for
//! clients that want richer error information (e.g., for IDE integration,
//! syntax highlighting on every keystroke, or autocompletion).
//!
//! # Error Recovery Strategy
//!
//! The doctor runs one of two passes. If the source parses cleanly, a
//! **semantic pass** runs the [`Validator`] against the AST. Otherwise, a
//! **recovering parse** collects the syntactic errors. The [rustdoc for
//! `diagnose`](diagnose) carries a Mermaid rendering of the complete pipeline;
//! the ASCII sketch below summarizes the flow for casual skimming.
//!
//! ```text
//! ┌───────────────────────────────────────────────────────────┐
//! │ Parser::parse(source)                                     │
//! │   ├─ success → Validator::validate(ast) → diagnostics     │
//! │   └─ error   → Parser::parse_recovering(blanked, doctor)  │
//! │                  └─ each failure → diagnose → repair      │
//! └───────────────────────────────────────────────────────────┘
//! ```
//!
//! The parser never edits the source. Wherever the recovering parse cannot
//! continue, it consults the doctor, which diagnoses the failure from where
//! it lies in the grammar, the expectations of its error, and the text around
//! it. If the diagnostic has a fix, the doctor answers the repair that makes
//! the parse continue as though the source had been edited by the fix, e.g.,
//! as though a missing `)` were present. The parser reads stray whitespace,
//! which may not separate tokens, e.g., U+00A0 NO-BREAK SPACE, as spaces of
//! the same length, and the doctor diagnoses each stray itself. Every position
//! is a position of the original source, so the spans of diagnostics and the
//! edits of suggestions need no mapping, and the whole diagnosis takes time
//! linear in the length of the source, however many errors it holds. The parse
//! ends when it succeeds or when an unfixable error is encountered.
//!
//! The semantic pass runs **only when the original source parsed cleanly** —
//! that is, when no fixes were applied. Semantic diagnostics (e.g., duplicate
//! parameters) point at spans the user actually typed; running the validator on
//! a fix-synthesized source would attach diagnostics to characters the user
//! never wrote, so semantic checks wait for a syntactically valid source.

use std::{
	borrow::Cow,
	collections::{HashMap, HashSet},
	fmt::{self, Display, Formatter},
	iter
};

use crate::{
	CompilationError, Parser, Validator,
	ast::{Direction, Event, Expression, Function, Node, Walk},
	parser::{
		Expectation, FailureSite, LoneArgument, NomErrorKind, Operand,
		PLACEHOLDER_OPERAND, PredicatedKind, Recovery, Repair, Silent, Site,
		Span, TokenSink, begins_misplaced_clause, begins_operand, begins_verb,
		canonical_name, is_bare_word_continue, is_bare_word_start,
		is_token_space, token, unclosed_name_ends
	},
	span::SourceSpan,
	text::{Arg, Localizable, Message, Text, Value, catalog, text}
};

////////////////////////////////////////////////////////////////////////////////
//                                   Types.                                   //
////////////////////////////////////////////////////////////////////////////////

/// The specific kind of diagnostic, indicating what went wrong.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DiagnosticKind
{
	/// An opening delimiter has no matching close.
	///
	/// # Examples
	/// `(3D6`, `{x`, `[1:6`
	UnclosedDelimiter
	{
		/// The opening delimiter character.
		opener: char,
		/// The expected closing delimiter character.
		expected_closer: char
	},

	/// A delimited construct is closed, but lacks the expression, name, or
	/// face within it.
	///
	/// # Examples
	/// `( )`, `{ }`, `[1: ]`, `3D[ ]`
	MissingExpression
	{
		/// The opening delimiter character.
		opener: char
	},

	/// A closing delimiter has no matching open.
	///
	/// # Examples
	/// `)3D6`, `]3D6`, `}3D6`
	UnopenedDelimiter
	{
		/// The unmatched closing delimiter character.
		closer: char
	},

	/// A binary operator is missing its right operand.
	///
	/// # Examples
	/// `3D6 +`, `1 + * 2`
	MissingRightOperand
	{
		/// The binary operator character.
		operator: char
	},

	/// A binary operator is missing its left operand.
	///
	/// # Examples
	/// `+ 3D6`
	MissingLeftOperand
	{
		/// The binary operator character.
		operator: char
	},

	/// A bare identifier appears where only `{identifier}` is legal.
	///
	/// # Examples
	/// `xD6`, `abcD12`
	BareIdentifier,

	/// Braced text begins with `#`, which no name may, since braced text that
	/// begins with `#` is reserved for notation other than names. There is no
	/// fix.
	///
	/// # Examples
	/// `{#x}`, `{ # x} + 1`
	ReservedName,

	/// A dice operator has no face specification.
	///
	/// # Examples
	/// `3D`, `3d`
	MissingDiceFaces,

	/// A `-` begins a value that has no digits: standard faces, a face of
	/// custom dice, or a value of the list of a reroll or explode clause. A
	/// sign must abut its digits.
	///
	/// # Examples
	/// `4d-`, `3D[1, -]`, `4D6 reroll in [-]`, `3D[1, - 2]`
	DanglingSign,

	/// A `drop` keyword is not followed by `lowest` or `highest`.
	///
	/// # Examples
	/// `4D6 drop`
	IncompleteDropClause,

	/// A drop clause follows something other than a dice expression.
	///
	/// # Examples
	/// `3 drop lowest`, `1 + drop highest`
	MisplacedDropClause,

	/// A `keep` keyword is not followed by `lowest` or `highest`.
	///
	/// # Examples
	/// `4D6 keep`
	IncompleteKeepClause,

	/// A keep clause follows something other than a dice expression.
	///
	/// # Examples
	/// `3 keep lowest`, `1 + keep highest`
	MisplacedKeepClause,

	/// A reroll clause follows something other than a dice expression.
	///
	/// # Examples
	/// `3 reroll = 1`, `1 + reroll = 1`
	MisplacedRerollClause,

	/// A `reroll` keyword is not followed by a predicate: a comparator or
	/// `in`.
	///
	/// # Examples
	/// `4D6 reroll`, `4D6 reroll 1`
	MissingRerollPredicate,

	/// The comparator of a reroll clause is not followed by a threshold.
	///
	/// # Examples
	/// `4D6 reroll =`, `4D6 reroll ≤ + 1`
	MissingRerollThreshold,

	/// The `in` of a reroll clause is not followed by a list or a range.
	///
	/// # Examples
	/// `4D6 reroll in`, `4D6 reroll in ..3`
	MissingRerollRangeStart,

	/// The start of the range of a reroll clause is not followed by `..` or
	/// `..=`.
	///
	/// # Examples
	/// `4D6 reroll in 1 3`, `4D6 reroll in 1`
	MissingRerollRangeOperator,

	/// The range operator of a reroll clause is not followed by the end of the
	/// range.
	///
	/// # Examples
	/// `4D6 reroll in 1..`, `4D6 reroll in 1..= + 1`
	MissingRerollRangeEnd,

	/// The count of the limit of a reroll clause, or its `∞` or `unlimited`,
	/// is not followed by `time` or `times`.
	///
	/// # Examples
	/// `4D6 reroll = 1 2`, `4D6 reroll = 1 ∞`
	MissingRerollTimes,

	/// An explode clause follows something other than a dice expression.
	///
	/// # Examples
	/// `3 explode = 6`, `1 + explode = 6`
	MisplacedExplodeClause,

	/// An `explode` keyword is not followed by a predicate: a comparator or
	/// `in`.
	///
	/// # Examples
	/// `4D6 explode`, `4D6 explode 6`
	MissingExplodePredicate,

	/// The comparator of an explode clause is not followed by a threshold.
	///
	/// # Examples
	/// `4D6 explode =`, `4D6 explode ≥ + 1`
	MissingExplodeThreshold,

	/// The `in` of an explode clause is not followed by a list or a range.
	///
	/// # Examples
	/// `4D6 explode in`, `4D6 explode in ..6`
	MissingExplodeRangeStart,

	/// The start of the range of an explode clause is not followed by `..` or
	/// `..=`.
	///
	/// # Examples
	/// `4D6 explode in 5 6`, `4D6 explode in 5`
	MissingExplodeRangeOperator,

	/// The range operator of an explode clause is not followed by the end of
	/// the range.
	///
	/// # Examples
	/// `4D6 explode in 5..`, `4D6 explode in 5..= + 1`
	MissingExplodeRangeEnd,

	/// The count of the limit of an explode clause, or its `∞` or
	/// `unlimited`, is not followed by `time` or `times`.
	///
	/// # Examples
	/// `4D6 explode = 6 2`, `4D6 explode = 6 ∞`
	MissingExplodeTimes,

	/// A call names a function that the language spells otherwise: `max` for
	/// `highest`, or `min` for `lowest`.
	///
	/// # Examples
	/// `max(1D20, 1D20)`, `min({POW} * 5, 99)`
	UnknownFunction
	{
		/// The name of the function, as written.
		name: String
	},

	/// A call of `highest` or `lowest` has only one argument, whose greatest
	/// or least is itself. Its argument is a value, not a pool of dice, so
	/// `highest(4D6)` is the sum of `4D6`, not its highest die.
	///
	/// # Examples
	/// `highest(4D6)`, `lowest({x} + 1)`
	LoneArgument,

	/// Two arguments of a call of `highest` or `lowest` lack the `,` between
	/// them.
	///
	/// # Examples
	/// `highest(1D20 1D20)`, `lowest(1, 2 3)`
	MissingComma,

	/// The last argument of a call of `highest` or `lowest`, or the last value
	/// of custom faces or of the list of a reroll or explode clause, is
	/// followed by a `,`.
	///
	/// # Examples
	/// `highest(1D20, 1D20,)`, `3D[1, 2, 3,]`, `4D6 reroll in [1, 2,]`
	TrailingComma,

	/// A call of `highest` or `lowest` stands ungrouped as a dice count, the
	/// faces of dice, the count of a drop, keep, reroll, or explode clause, or
	/// an operand of the predicate of a reroll or explode clause, where only a
	/// constant, a variable, a binding, or a group may.
	///
	/// # Examples
	/// `3Dhighest({x}, 4)`, `4D6 drop lowest lowest({x}, 2)`,
	/// `highest(1, 2)D6`
	UngroupedCall,

	/// A parameter definition is missing the `:` separator and body.
	///
	/// # Examples
	/// `{x}, {y}`, `{x}, {y} {x} + {y}`
	IncompleteParameterDefinition,

	/// A comma in the formal parameters is followed by another comma or by
	/// the `:`, rather than by a parameter.
	///
	/// # Examples
	/// `{x},: 1`, `{x}, , {y}: 1`
	MissingParameter,

	/// A valid expression is followed by unparsable input.
	///
	/// # Examples
	/// `3D6)`, `3D6 hello`
	TrailingInput,

	/// The input is empty or contains only whitespace.
	EmptyExpression,

	/// An unexpected token was encountered.
	UnexpectedToken,

	/// The input ended unexpectedly.
	UnexpectedEof,

	/// A formal parameter name was declared more than once. Unlike the kinds
	/// above — which are produced from
	/// [`ParseError`](crate::parser::ParseError) during the recovering parse —
	/// this kind is produced by the [`Validator`] semantic pass after a
	/// clean parse. The diagnostic's primary [`span`](Diagnostic::span) points
	/// at the duplicate occurrence; the [`related`](Diagnostic::related) list
	/// carries the span of the first occurrence.
	///
	/// # Examples
	/// `{x}, {x}: {x}`, `{a}, {b}, {b}: {a}`
	DuplicateParameter
	{
		/// The duplicated parameter name.
		name: String
	},

	/// A [local binding](crate::ast::Binding) uses a name that is already
	/// declared as a formal parameter. Not produced by the recovering parse —
	/// this kind is produced by the [`Validator`] semantic pass after a clean
	/// parse. The diagnostic's primary [`span`](Diagnostic::span) points at the
	/// binding-site name; the [`related`](Diagnostic::related) list carries the
	/// span of the colliding parameter declaration.
	///
	/// # Examples
	/// `{x}: {x}@(3D6) + {x}`
	BindingCollidesWithParameter
	{
		/// The colliding name.
		name: String
	},

	/// The same name is bound more than once by
	/// [local bindings](crate::ast::Binding) within a single function body.
	/// Not produced by the recovering parse — this kind is produced by the
	/// [`Validator`] semantic pass after a clean parse. The diagnostic's
	/// primary [`span`](Diagnostic::span) points at the duplicate binding-site
	/// name; the [`related`](Diagnostic::related) list carries the span of the
	/// first binding.
	///
	/// # Examples
	/// `{x}@(3D6) + {x}@(1D4)`, `{x}@({x}@(1))` (a binding nested within the
	/// bound expression of a binding of the same name)
	DuplicateBinding
	{
		/// The rebound name.
		name: String
	},

	/// A [variable reference](crate::ast::Variable) appears lexically before
	/// the [binding](crate::ast::Binding) that introduces its name. Not
	/// produced by the recovering parse — this kind is produced by the
	/// [`Validator`] semantic pass after a clean parse. The diagnostic's
	/// primary [`span`](Diagnostic::span) points at the offending reference;
	/// the [`related`](Diagnostic::related) list carries the span of the later
	/// binding site.
	///
	/// # Examples
	/// `{x} + {x}@(3D6)`, `{x}@({x})` (self-reference inside the bound
	/// expression)
	UseBeforeBind
	{
		/// The name that was referenced before being bound.
		name: String
	}
}

impl Localizable for DiagnosticKind
{
	fn text(&self) -> Text
	{
		match self
		{
			Self::UnclosedDelimiter { opener, .. } => text!(
				catalog::KIND_UNCLOSED_DELIMITER,
				opener = Value::code(opener.to_string())
			),
			Self::MissingExpression { opener } => text!(
				catalog::KIND_MISSING_EXPRESSION,
				opener = Value::code(opener.to_string())
			),
			Self::UnopenedDelimiter { closer } => text!(
				catalog::UNEXPECTED_TOKEN,
				token = Value::code(closer.to_string())
			),
			Self::MissingRightOperand { operator } => text!(
				catalog::KIND_MISSING_RIGHT_OPERAND,
				operator = Value::code(operator.to_string())
			),
			Self::MissingLeftOperand { operator } => text!(
				catalog::KIND_MISSING_LEFT_OPERAND,
				operator = Value::code(operator.to_string())
			),
			Self::BareIdentifier => text!(catalog::KIND_BARE_IDENTIFIER),
			Self::ReservedName => text!(catalog::KIND_RESERVED_NAME),
			Self::MissingDiceFaces => text!(catalog::KIND_MISSING_DICE_FACES),
			Self::DanglingSign => text!(catalog::KIND_DANGLING_SIGN),
			Self::IncompleteDropClause =>
			{
				text!(catalog::KIND_INCOMPLETE_DROP_CLAUSE)
			},
			Self::MisplacedDropClause =>
			{
				text!(catalog::KIND_MISPLACED_DROP_CLAUSE)
			},
			Self::IncompleteKeepClause =>
			{
				text!(catalog::KIND_INCOMPLETE_KEEP_CLAUSE)
			},
			Self::MisplacedKeepClause =>
			{
				text!(catalog::KIND_MISPLACED_KEEP_CLAUSE)
			},
			Self::MisplacedRerollClause =>
			{
				text!(catalog::KIND_MISPLACED_REROLL_CLAUSE)
			},
			Self::MissingRerollPredicate =>
			{
				text!(catalog::KIND_MISSING_REROLL_PREDICATE)
			},
			Self::MissingRerollThreshold =>
			{
				text!(catalog::KIND_MISSING_REROLL_THRESHOLD)
			},
			Self::MissingRerollRangeStart =>
			{
				text!(catalog::KIND_MISSING_REROLL_RANGE_START)
			},
			Self::MissingRerollRangeOperator =>
			{
				text!(catalog::KIND_MISSING_REROLL_RANGE_OPERATOR)
			},
			Self::MissingRerollRangeEnd =>
			{
				text!(catalog::KIND_MISSING_REROLL_RANGE_END)
			},
			Self::MisplacedExplodeClause =>
			{
				text!(catalog::KIND_MISPLACED_EXPLODE_CLAUSE)
			},
			Self::MissingExplodePredicate =>
			{
				text!(catalog::KIND_MISSING_EXPLODE_PREDICATE)
			},
			Self::MissingExplodeThreshold =>
			{
				text!(catalog::KIND_MISSING_EXPLODE_THRESHOLD)
			},
			Self::MissingExplodeRangeStart =>
			{
				text!(catalog::KIND_MISSING_EXPLODE_RANGE_START)
			},
			Self::MissingExplodeRangeOperator =>
			{
				text!(catalog::KIND_MISSING_EXPLODE_RANGE_OPERATOR)
			},
			Self::MissingExplodeRangeEnd =>
			{
				text!(catalog::KIND_MISSING_EXPLODE_RANGE_END)
			},
			Self::LoneArgument => text!(catalog::KIND_LONE_ARGUMENT),
			Self::UngroupedCall => text!(catalog::KIND_UNGROUPED_CALL),
			Self::IncompleteParameterDefinition =>
			{
				text!(catalog::KIND_INCOMPLETE_PARAMETER_DEFINITION)
			},
			Self::MissingParameter => text!(catalog::KIND_MISSING_PARAMETER),
			Self::TrailingInput => text!(catalog::KIND_TRAILING_INPUT),
			Self::EmptyExpression => text!(catalog::KIND_EMPTY_EXPRESSION),
			Self::UnexpectedToken => text!(catalog::KIND_UNEXPECTED_TOKEN),
			Self::UnexpectedEof => text!(catalog::KIND_UNEXPECTED_EOF),
			Self::MissingRerollTimes | Self::MissingExplodeTimes =>
			{
				text!(catalog::KIND_MISSING_TOKEN, token = Value::code("times"))
			},
			Self::MissingComma =>
			{
				text!(catalog::KIND_MISSING_TOKEN, token = Value::code(","))
			},
			Self::TrailingComma =>
			{
				text!(catalog::KIND_TRAILING_TOKEN, token = Value::code(","))
			},
			Self::UnknownFunction { name } => text!(
				catalog::KIND_UNKNOWN_FUNCTION,
				name = Value::code(name.clone())
			),
			Self::DuplicateParameter { name } => text!(
				catalog::KIND_DUPLICATE_PARAMETER,
				name = Value::code(name.clone())
			),
			Self::BindingCollidesWithParameter { name } => text!(
				catalog::KIND_BINDING_COLLIDES_WITH_PARAMETER,
				name = Value::code(name.clone())
			),
			Self::DuplicateBinding { name } => text!(
				catalog::KIND_DUPLICATE_BINDING,
				name = Value::code(name.clone())
			),
			Self::UseBeforeBind { name } => text!(
				catalog::KIND_USE_BEFORE_BIND,
				name = Value::code(name.clone())
			)
		}
	}
}

impl Display for DiagnosticKind
{
	fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result
	{
		write!(f, "{}", self.text())
	}
}

/// A diagnostic produced by the [`doctor`](diagnose).
///
/// # Notes
/// The `span` field refers to byte offsets in the **original** source string
/// passed to [`diagnose`], not in the corrected source.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Diagnostic
{
	/// The specific kind of error.
	pub kind: DiagnosticKind,

	/// The region of source text that is erroneous, as byte offsets in the
	/// original source.
	pub span: SourceSpan,

	/// The error message, as a [text](Text) that renders in English as its
	/// [`Display`], and that a host may render in any language.
	pub message: Text,

	/// Secondary spans that enrich the diagnostic with related context, such
	/// as the prior occurrence of a duplicate name. Each entry is a
	/// [`RelatedLabel`] whose span is in the **original** source coordinates.
	/// Empty for most parse-error diagnostics; populated by semantic
	/// diagnostics that naturally reference multiple source positions.
	pub related: Vec<RelatedLabel>,

	/// Suggested fixes, from most to least specific.
	pub suggestions: Vec<Suggestion>
}

/// A secondary source label attached to a [`Diagnostic`]. Used to point at
/// related positions in the source — for example, the prior declaration of a
/// duplicated parameter — without expanding the primary span of the
/// diagnostic.
///
/// # Notes
/// The `span` refers to byte offsets in the **original** source string.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RelatedLabel
{
	/// The byte range of the related region in the original source.
	pub span: SourceSpan,

	/// A short explanation of the relationship, such as `first declared
	/// here`, as a [text](Text).
	pub message: Text
}

impl Display for Diagnostic
{
	fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result
	{
		write!(f, "{} ({}): {}", self.kind, self.span, self.message)
	}
}

/// A suggested fix for a diagnostic: a set of [edits](Edit) to the original
/// source, in the manner of a quick fix in an editor.
///
/// # Notes
/// Each suggestion stands alone: its edits apply to the original source passed
/// to [`diagnose`], whether or not the fixes of other diagnostics are applied
/// too. The [`corrected_source`](DiagnoseResult::corrected_source) of the
/// [result](DiagnoseResult) is the source with the first suggestion of every
/// diagnostic applied. Where two fixes interact, e.g., where one removes
/// trailing input that begins with text that the other inserted, their edits
/// may overlap or abut, and `corrected_source` resolves the interaction.
///
/// For unambiguous fixes (e.g., `{x` → `{x}`), no edit has
/// [placeholders](Edit::placeholders). For ambiguous fixes (e.g., `3D` →
/// `3D6`), placeholders identify the inserted defaults that the user may want
/// to replace.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Suggestion
{
	/// A description of the fix, as a [text](Text).
	pub description: Text,

	/// The edits that make the fix, in ascending order of position. They do
	/// not overlap, though insertions may abut.
	pub edits: Vec<Edit>
}

impl Suggestion
{
	/// Apply the suggestion to the original source.
	///
	/// # Parameters
	/// - `source`: The source string originally passed to [`diagnose`].
	///
	/// # Returns
	/// The source with the [edits](Suggestion::edits) applied.
	///
	/// # Panics
	/// If an edit's [span](Edit::span) is out of bounds or does not fall on
	/// character boundaries of `source`, i.e., if `source` is not the source
	/// that was diagnosed.
	///
	/// # Examples
	/// ```rust
	/// use xdy::diagnostics::diagnose;
	///
	/// let result = diagnose("3D");
	/// let suggestion = &result.diagnostics[0].suggestions[0];
	/// assert_eq!(suggestion.apply("3D"), "3D6");
	/// ```
	pub fn apply(&self, source: &str) -> String
	{
		let mut corrected = String::with_capacity(source.len());
		let mut copied = 0;
		for edit in &self.edits
		{
			corrected.push_str(&source[copied..edit.span.start]);
			corrected.push_str(&edit.replacement);
			copied = edit.span.end;
		}
		corrected.push_str(&source[copied..]);
		corrected
	}
}

/// A replacement of one region of the original source, as part of a
/// [suggestion](Suggestion).
///
/// # Examples
/// Inserting `)` at the end of `(1`:
///
/// ```rust
/// use xdy::{SourceSpan, diagnostics::diagnose};
///
/// let result = diagnose("(1");
/// let edit = &result.diagnostics[0].suggestions[0].edits[0];
/// assert_eq!(edit.span, SourceSpan { start: 2, end: 2 });
/// assert_eq!(edit.replacement, ")");
/// ```
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Edit
{
	/// The byte range of the original source to replace. It is empty for an
	/// insertion.
	pub span: SourceSpan,

	/// The replacement text. It is empty for a deletion.
	pub replacement: String,

	/// The regions of the [replacement](Edit::replacement) that are defaults,
	/// which the user may want to replace. Empty for unambiguous fixes.
	pub placeholders: Vec<Placeholder>
}

/// A placeholder region in the [replacement](Edit::replacement) text of an
/// [edit](Edit).
///
/// A sophisticated UI can highlight these regions and present the
/// `valid_kinds` as a picker, allowing the user to type over the default
/// value.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Placeholder
{
	/// The byte range of the placeholder, relative to the start of the
	/// [replacement](Edit::replacement) text that contains it.
	pub span: SourceSpan,

	/// A description of what belongs here (e.g., `face count`, `operand`), as
	/// a [text](Text).
	pub description: Text,

	/// The kinds of expressions that are valid at this position, each as a
	/// [text](Text), e.g., `integer` or `{variable}`.
	pub valid_kinds: &'static [Text]
}

/// The result of diagnosing a source string.
///
/// # Notes
/// If all syntactic errors are fixable, `corrected_source` contains a
/// parseable source string with the first suggestion of each applied. If any
/// syntactic error is unfixable, `corrected_source` is `None`. Semantic
/// diagnostics arise only from a source that already parses, and their
/// suggestions are never applied, so `corrected_source` is then the original
/// source.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DiagnoseResult
{
	/// The diagnostics collected during analysis, in source order.
	pub diagnostics: Vec<Diagnostic>,

	/// The fully corrected source string, if all errors were fixable. This
	/// string will parse cleanly via [`Parser::parse`].
	pub corrected_source: Option<String>
}

/// Declare a valid kind of source text, shown as written: `{variable}`.
macro_rules! code_kind {
	($code:literal) => {
		Text {
			message: &catalog::VALID_KIND_CODE,
			args: Cow::Borrowed(&[Arg::new(
				"code",
				Value::Code(Cow::Borrowed($code))
			)])
		}
	};
}

/// The valid kind `{variable}`.
const VARIABLE_KIND: Text = code_kind!("{variable}");

/// The valid kind `(expression)`.
const GROUP_KIND: Text = code_kind!("(expression)");

/// The valid kind `lowest`.
const LOWEST_KIND: Text = code_kind!("lowest");

/// The valid kind `highest`.
const HIGHEST_KIND: Text = code_kind!("highest");

/// The valid kind `..`.
const HALF_OPEN_KIND: Text = code_kind!("..");

/// The valid kind `..=`.
const INCLUSIVE_KIND: Text = code_kind!("..=");

/// The valid kind `integer`.
const INTEGER_KIND: Text = Text::fixed(&catalog::INTEGER);

/// The valid kind `dice expression`.
const DICE_EXPRESSION_KIND: Text = Text::fixed(&catalog::DICE_EXPRESSION);

/// Valid expression kinds for operand positions.
const OPERAND_KINDS: &[Text] = &[
	INTEGER_KIND,
	VARIABLE_KIND,
	GROUP_KIND,
	DICE_EXPRESSION_KIND
];

/// Valid expression kinds for face count positions.
const FACE_COUNT_KINDS: &[Text] = &[INTEGER_KIND, VARIABLE_KIND, GROUP_KIND];

/// Valid expression kinds for positions that only a dice expression may fill.
const DICE_KINDS: &[Text] = &[DICE_EXPRESSION_KIND];

/// Valid kinds for the digits after the sign of a value.
const DIGITS_KINDS: &[Text] = &[Text::fixed(&catalog::VALID_KIND_DIGITS)];

/// Valid kinds for the direction of a drop or keep clause.
const DIRECTION_KINDS: &[Text] = &[LOWEST_KIND, HIGHEST_KIND];

/// Valid kinds for the predicate of a reroll or explode clause.
const PREDICATE_KINDS: &[Text] = &[
	Text::fixed(&catalog::VALID_KIND_COMPARISON),
	Text::fixed(&catalog::VALID_KIND_LIST),
	Text::fixed(&catalog::VALID_KIND_RANGE)
];

/// Valid expression kinds for the threshold of a reroll or explode clause, and
/// the endpoints of its range.
const THRESHOLD_KINDS: &[Text] = &[INTEGER_KIND, VARIABLE_KIND, GROUP_KIND];

/// Valid kinds for the operator of the range of a reroll or explode clause.
const RANGE_OPERATOR_KINDS: &[Text] = &[HALF_OPEN_KIND, INCLUSIVE_KIND];

/// A part of a reroll or explode clause that may be missing, each of which has
/// a [kind](DiagnosticKind) of diagnostic for either clause.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum ClausePart
{
	/// The predicate, after the verb.
	Predicate,

	/// The threshold of a comparison, after its comparator.
	Threshold,

	/// What follows `in`: a list, or the start of a range.
	RangeStart,

	/// The operator of a range, after its start.
	RangeOperator,

	/// The end of a range, after its operator.
	RangeEnd,

	/// The `time` or `times` of a limit, after its count, `∞`, or
	/// `unlimited`.
	Times
}

impl ClausePart
{
	/// Answer the kind of the diagnostic for this part, missing from a clause
	/// of the specified kind.
	///
	/// # Parameters
	/// - `kind`: The kind of the clause.
	///
	/// # Returns
	/// The kind of the diagnostic.
	const fn missing(self, kind: PredicatedKind) -> DiagnosticKind
	{
		match (kind, self)
		{
			(PredicatedKind::Reroll, Self::Predicate) =>
			{
				DiagnosticKind::MissingRerollPredicate
			},
			(PredicatedKind::Reroll, Self::Threshold) =>
			{
				DiagnosticKind::MissingRerollThreshold
			},
			(PredicatedKind::Reroll, Self::RangeStart) =>
			{
				DiagnosticKind::MissingRerollRangeStart
			},
			(PredicatedKind::Reroll, Self::RangeOperator) =>
			{
				DiagnosticKind::MissingRerollRangeOperator
			},
			(PredicatedKind::Reroll, Self::RangeEnd) =>
			{
				DiagnosticKind::MissingRerollRangeEnd
			},
			(PredicatedKind::Reroll, Self::Times) =>
			{
				DiagnosticKind::MissingRerollTimes
			},
			(PredicatedKind::Explode, Self::Predicate) =>
			{
				DiagnosticKind::MissingExplodePredicate
			},
			(PredicatedKind::Explode, Self::Threshold) =>
			{
				DiagnosticKind::MissingExplodeThreshold
			},
			(PredicatedKind::Explode, Self::RangeStart) =>
			{
				DiagnosticKind::MissingExplodeRangeStart
			},
			(PredicatedKind::Explode, Self::RangeOperator) =>
			{
				DiagnosticKind::MissingExplodeRangeOperator
			},
			(PredicatedKind::Explode, Self::RangeEnd) =>
			{
				DiagnosticKind::MissingExplodeRangeEnd
			},
			(PredicatedKind::Explode, Self::Times) =>
			{
				DiagnosticKind::MissingExplodeTimes
			},
		}
	}
}

/// The names that other languages give the functions of the language, and the
/// direction of the call that the language spells them as.
const MISNAMED_CALLS: &[(&str, Direction)] =
	&[("max", Direction::Highest), ("min", Direction::Lowest)];

////////////////////////////////////////////////////////////////////////////////
//                              Error analysis.                               //
////////////////////////////////////////////////////////////////////////////////

/// The doctor's [recovery policy](Recovery). The parser consults it at each
/// [failure](FailureSite) of a single recovering parse of the source; it
/// diagnoses the failure and, if it can, answers the [repair](Repair) that
/// makes the parse continue as though the source had been edited by the first
/// suggestion of the diagnostic.
///
/// The parser reads the source with its [stray whitespace](stray_whitespace)
/// replaced by spaces of the same length, which the doctor diagnoses itself, so
/// every position is a position of the original source, and the diagnostics
/// and their edits need no mapping. To keep the whole diagnosis linear in the
/// length of the source, the doctor inspects the text around a failure in
/// constant amortized time: the whitespace before the failure, which it
/// remembers for the next failure at the same position, and the token at the
/// failure, which the repair consumes. Only a failure after formal parameters,
/// which happens at most once, inspects the parameters in full, and only a
/// variable without its `}` inspects its name in full, which ends where the
/// next name can begin.
///
/// # Type parameters
/// - `'src`: The lifetime of the source text.
#[derive(Debug)]
struct Doctor<'src>
{
	/// The source text that the parser reads: the original source, with its
	/// stray whitespace replaced by spaces.
	source: &'src str,

	/// The original source.
	original: &'src str,

	/// The byte offsets of the start and end of each character of [stray
	/// whitespace](stray_whitespace) in the original source, in order.
	strays: Vec<(usize, usize)>,

	/// The byte offset of the end of the source without its trailing
	/// whitespace. A failure at or beyond it is at the end of the input.
	content_end: usize,

	/// The diagnostics, in the order of the failures.
	diagnostics: Vec<Diagnostic>,

	/// The edits of the first suggestions of the diagnostics, in the order of
	/// the failures.
	fixes: Vec<Edit>,

	/// The compound fix whose tokens the parser is still supplying, if any.
	compound: Option<Compound>,

	/// The state of the diagnosis.
	state: State,

	/// The last position whose preceding character the doctor looked for, and
	/// that character and its byte offset, if any.
	preceding: Option<(usize, Option<(char, usize)>)>,

	/// The byte offsets of the start and end of the last [bare
	/// word](crate::parser::bare_word) that the doctor scanned.
	bare_word: Option<(usize, usize)>,

	/// Whether a fix removes trailing input.
	trailing: bool,

	/// The byte offset of a misplaced `drop`, before which a fix supplied a
	/// dice expression, if the parser has yet to read the `d` of the `drop`
	/// as its dice operator, and fail at its faces.
	reread: Option<usize>,

	/// The byte offset of a misplaced `keep`, `reroll`, or `explode`, before
	/// which a fix
	/// supplied a dice expression where an expression was expected, if the
	/// parser has yet to read the operand that the fix supplied as a dice
	/// count, and fail at the missing dice operator.
	misplaced_clause: Option<usize>,

	/// The byte offsets of the start and end of the last run of unopened
	/// closing delimiters that fixes discarded, separated by whitespace only.
	skipped: Option<(usize, usize)>,

	/// For each call that a fix groups, whose `)` the parser has yet to
	/// supply, from the outermost: the byte offset of the call, where the
	/// fix supplied the `(`, and the index of its diagnostic, to whose fix
	/// the `)` belongs.
	wraps: Vec<(usize, usize)>,

	/// For each call whose name a fix replaced, as `highest` for `max`: the
	/// byte offset of the call, and the index of the fix, which a fix that
	/// replaces the whole call supersedes.
	renames: HashMap<usize, usize>,

	/// The byte offset of the `)` after the last trailing comma that a fix
	/// removed, and the index of the fix, which a fix that replaces the `)`
	/// supersedes.
	trailing_comma: Option<(usize, usize)>
}

/// The state of a [diagnosis](Doctor).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum State
{
	/// Every failure so far has a fix.
	Fixing,

	/// A fix replaced the rest of the source, so no later failure matters.
	Supplanted,

	/// A failure has no fix.
	Unfixable
}

/// Where a [bare identifier](DiagnosticKind::BareIdentifier) lies.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum Place
{
	/// At the start of the input, where formal parameters may begin.
	Start,

	/// After the `,` of a formal parameter.
	Parameters,

	/// Within an expression.
	Expression
}

/// The [doctor's](Doctor) analysis of a failure.
#[derive(Debug)]
enum Analysis
{
	/// A diagnostic, and the repair that corresponds to its first suggestion,
	/// or [`Stop`](Repair::Stop) if it has none.
	Diagnosed(Diagnostic, Repair),

	/// A diagnostic whose first suggestion replaces the rest of the source,
	/// and whose repair is therefore [`Fix`](Repair::Fix), which supplies the
	/// first token of the replacement.
	Supplanting(Diagnostic),

	/// The first token of a compound fix, whose repair is
	/// [`Fix`](Repair::Fix).
	Compound(Compound)
}

impl<'src> Doctor<'src>
{
	/// Create a doctor for the specified source.
	///
	/// # Parameters
	/// - `source`: The source text that the parser reads: the original source,
	///   with its stray whitespace replaced by spaces of the same length.
	/// - `original`: The original source.
	/// - `strays`: The byte offsets of the start and end of each character of
	///   [stray whitespace](stray_whitespace) in the original source, in order.
	///
	/// # Returns
	/// The doctor.
	fn new(
		source: &'src str,
		original: &'src str,
		strays: Vec<(usize, usize)>
	) -> Self
	{
		Self {
			source,
			original,
			strays,
			content_end: source.trim_end_matches(is_token_space).len(),
			diagnostics: Vec::new(),
			fixes: Vec::new(),
			compound: None,
			state: State::Fixing,
			preceding: None,
			bare_word: None,
			trailing: false,
			reread: None,
			misplaced_clause: None,
			skipped: None,
			wraps: Vec::new(),
			renames: HashMap::new(),
			trailing_comma: None
		}
	}

	/// Finish the diagnosis, once the recovering parse is over.
	///
	/// # Parameters
	/// - `recovered`: Whether the recovering parse succeeded.
	///
	/// # Returns
	/// The result of the diagnosis.
	fn finish(mut self, recovered: bool) -> DiagnoseResult
	{
		self.finish_compound();
		// The parser declines a repair that it cannot make, in which case the
		// parse fails although the doctor fixed every failure.
		let fixed = match self.state
		{
			State::Fixing => recovered,
			State::Supplanted => true,
			State::Unfixable => false
		};
		self.diagnose_strays();
		let corrected_source = fixed.then(|| {
			// An insertion precedes a replacement at the same position, whose
			// text it therefore cannot have followed.
			self.fixes
				.sort_by_key(|edit| (edit.span.start, edit.span.end));
			let mut corrected = apply(self.original, &self.fixes);
			// The removal of trailing input leaves no trailing whitespace, not
			// even whitespace that an earlier fix inserted.
			if self.trailing
			{
				corrected
					.truncate(corrected.trim_end_matches(is_token_space).len());
			}
			corrected
		});
		DiagnoseResult {
			diagnostics: self.diagnostics,
			corrected_source
		}
	}

	/// Diagnose the [stray whitespace](stray_whitespace), and record the fixes,
	/// but not where another fix replaces it, e.g., within trailing input that
	/// a fix removes. The diagnostics of the strays join the others in source
	/// order: each precedes the first other diagnostic that begins after it.
	fn diagnose_strays(&mut self)
	{
		let mut replaced = self
			.fixes
			.iter()
			.filter(|edit| edit.span.start < edit.span.end)
			.map(|edit| (edit.span.start, edit.span.end))
			.collect::<Vec<_>>();
		replaced.sort_unstable();
		let mut replaced = replaced.into_iter().peekable();
		// The greatest end of the regions that begin at or before a stray.
		let mut reach = 0;
		let mut strays = Vec::new();
		for &(start, end) in &self.strays
		{
			while let Some((_, region_end)) =
				replaced.next_if(|&(region_start, _)| region_start <= start)
			{
				reach = reach.max(region_end);
			}
			if reach < end
			{
				let diagnostic =
					make_stray_whitespace(self.original, start, end);
				self.fixes.extend(diagnostic.suggestions[0].edits.clone());
				strays.push(diagnostic);
			}
		}
		let mut strays = strays.into_iter().peekable();
		let others = std::mem::take(&mut self.diagnostics);
		for diagnostic in others
		{
			self.diagnostics.extend(iter::from_fn(|| {
				strays.next_if(|stray| stray.span.start < diagnostic.span.start)
			}));
			self.diagnostics.push(diagnostic);
		}
		self.diagnostics.extend(strays);
	}

	/// Record the diagnostic of the pending compound fix, if any.
	fn finish_compound(&mut self)
	{
		if let Some(compound) = self.compound.take()
		{
			self.record(compound.diagnostic(self.source));
		}
	}

	/// Record a diagnostic, and the edits of its first suggestion, if any.
	///
	/// # Parameters
	/// - `diagnostic`: The diagnostic.
	fn record(&mut self, diagnostic: Diagnostic)
	{
		if let Some(first) = diagnostic.suggestions.first()
		{
			self.fixes.extend(first.edits.iter().cloned());
		}
		self.diagnostics.push(diagnostic);
	}

	/// Supersede an earlier fix with a later one whose edit replaces the
	/// region of the source that the earlier one edits, so that the edits of
	/// the fixes do not overlap. The earlier fix becomes an empty insertion at
	/// the start of the later edit, which therefore applies first, and changes
	/// nothing.
	///
	/// # Parameters
	/// - `index`: The index of the earlier fix.
	/// - `at`: The byte offset of the start of the later edit.
	fn supersede(&mut self, index: usize, at: usize)
	{
		self.fixes[index] = insertion(at, "");
	}

	/// Diagnose a call that stands ungrouped where only an atom may, whose fix
	/// groups it, and record the diagnostic, with the `(` of its fix, in source
	/// order: after the diagnostics of the call's own failures, if the parser
	/// read the call before it reached the failure, as it does for a dice
	/// count. The parser supplies the `)` later, at a [`Site::Closer`], which
	/// [`close_wrap`](Self::close_wrap) adds to the fix.
	///
	/// # Parameters
	/// - `pos`: The byte offset of the call.
	/// - `operand`: The operand that the call stands as.
	fn wrap(&mut self, pos: usize, operand: Operand)
	{
		self.finish_compound();
		let diagnostic = make_ungrouped_call(self.source, pos, operand);
		let index = self
			.diagnostics
			.partition_point(|diagnostic| diagnostic.span.start <= pos);
		debug_assert!(
			self.wraps.last().is_none_or(|&(_, last)| last < index),
			"a call grouped later lies within one grouped earlier"
		);
		self.fixes
			.extend(diagnostic.suggestions[0].edits.iter().cloned());
		self.diagnostics.insert(index, diagnostic);
		self.wraps.push((pos, index));
	}

	/// Supply the `)` of the innermost call that a fix groups, if the parser
	/// needs it at the specified failure.
	///
	/// # Parameters
	/// - `site`: The failure.
	///
	/// # Returns
	/// `true` if the doctor supplied the `)`, `false` otherwise.
	fn close_wrap(&mut self, site: &FailureSite<'src>) -> bool
	{
		let Some(&(call, index)) = self.wraps.last()
		else
		{
			return false;
		};
		if site.site
			!= (Site::Closer {
				opener: call,
				closer: ')'
			})
		{
			return false;
		}
		self.wraps.pop();
		let edit = insertion(site.position(), ")");
		self.diagnostics[index].suggestions[0]
			.edits
			.push(edit.clone());
		self.fixes.push(edit);
		true
	}

	/// Answer the nearest character before a position that is not whitespace,
	/// and its byte offset. The answer for the last position asked about is
	/// remembered, since several failures may lie at the same position.
	/// Otherwise, since every failure but one at the end of the input lies at
	/// a character that is not whitespace, the whitespace scanned for
	/// different failures does not overlap.
	///
	/// # Parameters
	/// - `pos`: The byte offset of the position.
	///
	/// # Returns
	/// The character and its byte offset, if any.
	fn preceding(&mut self, pos: usize) -> Option<(char, usize)>
	{
		if let Some((at, preceding)) = self.preceding
			&& at == pos
		{
			return preceding;
		}
		let before = |end: usize| {
			self.source[..end]
				.char_indices()
				.rev()
				.find(|(_, c)| !is_token_space(*c))
				.map(|(i, c)| (c, i))
		};
		// Look past discarded delimiters, as though they were whitespace.
		let preceding = match (before(pos), self.skipped)
		{
			(Some((_, i)), Some((start, end))) if start <= i && i < end =>
			{
				before(start)
			},
			(preceding, _) => preceding
		};
		self.preceding = Some((pos, preceding));
		preceding
	}

	/// Record that a fix discards an unopened closing delimiter.
	///
	/// # Parameters
	/// - `start`: The byte offset of the delimiter.
	/// - `end`: The byte offset of the end of the delimiter.
	fn skip(&mut self, start: usize, end: usize)
	{
		self.skipped = match self.skipped
		{
			Some((first, last))
				if self.source[last..start]
					.trim_matches(is_token_space)
					.is_empty() =>
			{
				Some((first, end))
			},
			_ => Some((start, end))
		};
	}

	/// Answer the byte offset of the end of the [bare
	/// word](crate::parser::bare_word) that begins at a position, if any. A
	/// bare word that begins within the last bare word scanned ends where that
	/// one does, so its end is not scanned again.
	///
	/// # Parameters
	/// - `pos`: The byte offset of the position.
	///
	/// # Returns
	/// The byte offset of the end of the bare word, if one begins at `pos`.
	fn bare_word_end(&mut self, pos: usize) -> Option<usize>
	{
		if !self.source[pos..].starts_with(is_bare_word_start)
		{
			return None;
		}
		if let Some((start, end)) = self.bare_word
			&& start <= pos
			&& pos < end
		{
			return Some(end);
		}
		let remaining = &self.source[pos..];
		let end = pos
			+ remaining
				.find(|c: char| !is_bare_word_continue(c))
				.unwrap_or(remaining.len());
		self.bare_word = Some((pos, end));
		Some(end)
	}

	/// Analyze a failure, choosing the diagnostic and repair from the site of
	/// the failure, the expectations of its error, and the text around it.
	///
	/// # Parameters
	/// - `site`: The failure.
	///
	/// # Returns
	/// The analysis.
	fn analyze(&mut self, site: &FailureSite<'src>) -> Analysis
	{
		let source = self.source;
		let pos = site.position();
		let at_eof = pos >= self.content_end;
		let is_goal = matches!(site.site, Site::Goal { .. });

		// Collect all expectations at the position of the failure.
		let expectations = site
			.error
			.errors
			.iter()
			.flat_map(|(_, kind)| kind.expectations())
			.collect::<Vec<_>>();

		// Check for specific patterns based on the failure and the source.
		let expects_expression = expectations.iter().any(|e| {
			matches!(e, Expectation::Integer | Expectation::DiceExpression)
				|| e.is_token("(")
				|| e.is_token("{")
				|| e.is_token("[")
				|| e.is_token("-")
		});
		let expects_delimiter = expectations.iter().find_map(|e| match e
		{
			_ if e.is_token(")") => Some(('(', ')')),
			_ if e.is_token("]") => Some(('[', ']')),
			_ if e.is_token("}") => Some(('{', '}')),
			_ => None
		});

		// Pattern: closing brace of a variable expected → unclosed delimiter.
		// The name reads everything up to the next brace or the end of the
		// input, so break it early, before an operator or delimiter, if it has
		// one; otherwise, close it at the failure. The name ends at the
		// failure, and the next one begins at or after it, so no two scans of
		// names overlap.
		if let Site::Closer {
			opener: opener_pos,
			closer: '}'
		} = site.site
		{
			let name = source[opener_pos + 1..pos].trim_start();
			let start = pos - name.len();
			let ends = unclosed_name_ends(name)
				.into_iter()
				.flatten()
				.map(|length| start + length)
				.collect::<Vec<_>>();
			let repair = ends
				.first()
				.map_or(Repair::Fix, |&end| Repair::Break { end });
			return Analysis::Diagnosed(
				make_unclosed_brace(source, opener_pos, &ends, pos, at_eof),
				repair
			);
		}

		// Pattern: closing delimiter expected at EOF → unclosed delimiter.
		if at_eof
			&& let Some((opener, closer)) = expects_delimiter
			&& let Site::Closer {
				opener: opener_pos, ..
			} = site.site
		{
			return Analysis::Diagnosed(
				make_unclosed_delimiter(opener, closer, opener_pos, pos),
				Repair::Fix
			);
		}

		// Pattern: a call whose `,` or `)` is missing, or that has a lone
		// argument, or a trailing comma.
		if let Some(analysis) = self.incomplete_call(site, at_eof)
		{
			return analysis;
		}

		// Pattern: a call of `max` or `min`, where an expression may begin,
		// which the language spells `highest` or `lowest`.
		if let Site::Goal { operand: None, .. } = site.site
			&& expects_expression
			&& let Some(&(name, direction)) =
				MISNAMED_CALLS.iter().find(|(name, _)| {
					source[pos..].strip_prefix(name).is_some_and(|after| {
						after
							.trim_start_matches(is_token_space)
							.starts_with('(')
					})
				})
		{
			let end = pos + name.len();
			self.renames.insert(pos, self.fixes.len());
			return Analysis::Diagnosed(
				make_unknown_function(name, direction, pos),
				Repair::Call { end, direction }
			);
		}

		// Pattern: a drop clause that follows no dice expression, e.g.,
		// `3 drop lowest`, whose `d` the parser read as a dice operator, or
		// `1 + drop lowest`, where an expression was expected, rather than a
		// bare name that splits `drop` at its `d`. After an operand, the parse
		// supplies faces and reads the `drop` again. Where an expression was
		// expected, the parse supplies an operand, which it reads as the count
		// of a dice expression whose operator is the `d` of `drop`, and the
		// faces then fail, as after an operand.
		let misplaced_drop = match site.site
		{
			Site::Faces => self
				.preceding(pos)
				.filter(|&(c, d_pos)| {
					c == 'd' && begins_verb(&source[d_pos..], "drop")
				})
				.map(|(_, d_pos)| d_pos),
			// An operand of a reroll or explode is no dice expression, so a
			// supplied
			// operand would read as the operand itself, not as a dice count.
			Site::Goal { operand: None, .. }
				if expects_expression
					&& begins_verb(&source[pos..], "drop") =>
			{
				Some(pos)
			},
			_ => None
		};
		if let Some(drop_pos) = misplaced_drop
		{
			let after_operand = site.site == Site::Faces;
			let repair = if after_operand
			{
				Repair::Reread
			}
			else
			{
				self.reread = Some(drop_pos);
				Repair::Fix
			};
			return Analysis::Diagnosed(
				make_misplaced_clause(source, drop_pos, "drop", after_operand),
				repair
			);
		}

		// Pattern: a keep, reroll, or explode clause that follows no dice
		// expression, e.g., `3 keep lowest`, after a dice count, or `1 +
		// reroll = 1`,
		// where an expression was expected, rather than a bare name. After a
		// dice count, the parse supplies the dice operator and faces. Where an
		// expression was expected, the parse supplies an operand, which it
		// reads as a dice count, and then fails at the dice operator, as after
		// a dice count.
		let verb = begins_misplaced_clause(&source[pos..]);
		let misplaced = match (site.site, verb)
		{
			(Site::DiceOperator, Some(verb)) => Some((verb, true)),
			(Site::Goal { operand: None, .. }, Some(verb))
				if expects_expression =>
			{
				Some((verb, false))
			},
			_ => None
		};
		if let Some((verb, after_operand)) = misplaced
		{
			if !after_operand
			{
				self.misplaced_clause = Some(pos);
			}
			return Analysis::Diagnosed(
				make_misplaced_clause(source, pos, verb, after_operand),
				Repair::Fix
			);
		}

		// Pattern: expression expected, and the text at the error position is
		// an identifier → bare identifier in expression context. The
		// identifier must begin the goal or the faces, which a `-` might
		// begin instead.
		let reads_variable = match site.site
		{
			// The faces of dice, or an operand of a reroll or explode, may
			// begin with a `-`, as its sign.
			Site::Faces
			| Site::Goal {
				operand: Some(_), ..
			} => self.preceding(pos).is_none_or(|(c, _)| c != '-'),
			Site::Goal { .. } => true,
			_ => false
		};
		if expects_expression && !at_eof && reads_variable
		{
			// Only a name at the start of the input may begin formal
			// parameters.
			let place = if is_goal && self.preceding(pos).is_none()
			{
				Place::Start
			}
			else
			{
				Place::Expression
			};
			if let Some((diagnostic, end)) = self.bare_identifier_at(pos, place)
			{
				return Analysis::Diagnosed(
					diagnostic,
					Repair::Variable { end }
				);
			}
		}

		// Pattern: a reroll or explode clause that lacks part of its
		// predicate, which the context of the operand that failed tells: its
		// threshold, or the start or the end of its range; or that lacks the
		// whole predicate, its range operator, or the `time` or `times` of its
		// limit.
		if let Some(diagnostic) = self.incomplete_predicated(site, at_eof)
		{
			return Analysis::Diagnosed(diagnostic, Repair::Fix);
		}

		// Pattern: formal parameter expected after `,`, and the text after
		// the `,` is braced text that begins with `#` → reserved name; or an
		// identifier → bare identifier as formal parameter; or another `,` or
		// the `:` → a stray comma.
		if site.site == Site::ParameterName
		{
			let start = source.len()
				- source[pos..].trim_start_matches(is_token_space).len();
			if source[start..].starts_with('{')
				&& let Some(diagnostic) = make_reserved_name(source, start)
			{
				return Analysis::Diagnosed(diagnostic, Repair::Stop);
			}
			if let Some((diagnostic, end)) =
				self.bare_identifier_at(start, Place::Parameters)
			{
				return Analysis::Diagnosed(
					diagnostic,
					Repair::Variable { end }
				);
			}
			if source[start..].starts_with([',', ':'])
				&& source[..pos].ends_with(',')
			{
				return Analysis::Diagnosed(
					make_missing_parameter(pos - 1, start),
					Repair::Retract
				);
			}
		}

		// Pattern: a name that begins with `#` → reserved name, with no fix.
		if let Site::VariableName { opener } = site.site
			&& let Some(diagnostic) = make_reserved_name(source, opener)
		{
			return Analysis::Diagnosed(diagnostic, Repair::Stop);
		}

		// Pattern: a `-` that begins standard faces or a value of a list, but
		// that no digits follow → dangling sign. Where no value follows, the
		// fix supplies placeholder digits after the sign; where digits follow
		// after whitespace, which a sign must abut, there is no fix. A sign
		// before something else that may begin an operand, e.g., `x` in
		// `3D[-x]`, is no dangling sign, but a malformed value; but a clause,
		// e.g., `drop` in `4d- drop lowest`, may follow faces.
		if matches!(site.site, Site::Faces | Site::FaceValue { .. })
			&& source[..pos].ends_with('-')
		{
			let after = source[pos..].trim_start_matches(is_token_space);
			let spaced = after.len() < source.len() - pos
				&& after.starts_with(|c: char| c.is_ascii_digit());
			let clause = begins_verb(after, "drop")
				|| begins_misplaced_clause(after).is_some();
			let missing = at_eof
				|| clause
				|| !(begins_operand(after) || after.starts_with('∞'));
			if spaced || missing
			{
				let digits = match site.site
				{
					_ if spaced => None,
					Site::Faces => Some("6"),
					_ => Some("0")
				};
				let repair = if spaced { Repair::Stop } else { Repair::Fix };
				return Analysis::Diagnosed(
					make_dangling_sign(pos - 1, digits),
					repair
				);
			}
		}

		// Pattern: expression or identifier expected after delimiter/operator.
		let expects_identifier =
			expectations.contains(&Expectation::Identifier);
		if (expects_expression || expects_identifier)
			&& let Some((prev, prev_pos)) = self.preceding(pos)
		{
			if (prev == 'd' || prev == 'D')
				&& (is_goal || site.site == Site::Faces)
			{
				return Analysis::Diagnosed(
					make_missing_dice_faces(source, prev_pos),
					Repair::Fix
				);
			}
			if "+-*×/÷%^".contains(prev) && is_goal
			{
				return Analysis::Diagnosed(
					make_missing_right_operand(source, prev, prev_pos, pos),
					Repair::Fix
				);
			}
			// Opening delimiter with no expression inside:
			// e.g., `(` → `(0)`, `[` → `[0:0]`, `{` → `{x}`; or a call without
			// its arguments, e.g., `highest(` → `highest(0, 0)`, or without an
			// argument after a comma, e.g., `highest(1,` → `highest(1, 0)`.
			if let Site::Goal {
				call: Some(opener), ..
			} = site.site
			{
				let shape = match prev
				{
					'(' => Some(Shape::Arguments),
					',' => Some(Shape::Argument),
					_ => None
				};
				if let Some(shape) = shape
				{
					return Analysis::Compound(Compound::new(
						shape, opener, pos
					));
				}
			}
			let shape = match (prev, site.site)
			{
				('(', Site::Goal { .. }) => Some(Shape::Group),
				('[', Site::Goal { .. }) => Some(Shape::Range),
				// Only a face that is missing, not one that is malformed, e.g.,
				// `x` in `3D[x]`, has a placeholder.
				('[', Site::FaceValue { .. })
					if at_eof || source[pos..].starts_with(']') =>
				{
					Some(Shape::CustomFaces)
				},
				('{', Site::VariableName { .. }) => Some(Shape::Variable),
				_ => None
			};
			if let Some(shape) = shape
			{
				return Analysis::Compound(Compound::new(shape, prev_pos, pos));
			}
			// After `:` inside a range, e.g., `[1:` → insert end expression and
			// `]`.
			if prev == ':'
				&& let Site::Goal {
					range: Some(bracket),
					..
				} = site.site
			{
				return Analysis::Compound(Compound::new(
					Shape::RangeEnd,
					bracket,
					pos
				));
			}
		}

		// Pattern: direction expected → incomplete drop or keep clause. The
		// verb ends just before the whitespace before the direction.
		if let Site::Direction { keep } = site.site
			&& expectations
				.iter()
				.any(|e| e.is_token("lowest") || e.is_token("highest"))
			&& let Some((last, last_pos)) = self.preceding(pos)
		{
			let verb_end = last_pos + last.len_utf8();
			return Analysis::Diagnosed(
				make_incomplete_clause(keep, verb_end),
				Repair::Fix
			);
		}

		// Pattern: operator at start of input, perhaps after unopened closing
		// delimiters that earlier fixes discarded → missing left operand.
		if !at_eof && (pos == 0 || self.skipped == Some((0, pos))) && is_goal
		{
			let ch = source[pos..].chars().next().unwrap_or('\0');
			if "+-*×/÷%^".contains(ch)
			{
				return Analysis::Diagnosed(
					make_missing_left_operand(source, ch, pos),
					Repair::Fix
				);
			}
		}

		// Pattern: empty or whitespace-only input.
		if at_eof && is_goal && self.preceding(pos).is_none()
		{
			// The expression supplants the whitespace, but not the delimiters
			// that earlier fixes discarded.
			let start = self.skipped.map_or(0, |(_, end)| end);
			return Analysis::Diagnosed(
				make_empty_expression(start, source.len()),
				Repair::Fix
			);
		}

		// Pattern: formal parameters, missing `:` and perhaps body.
		if site.site == Site::ParameterColon
			&& expectations
				.iter()
				.any(|e| e.is_token(",") || e.is_token(":"))
			&& let Some(analysis) = self.incomplete_parameters(pos)
		{
			return analysis;
		}

		// Pattern: bare closing delimiter where an expression was expected →
		// the user has a spurious `)`, `]`, or `}` with no matching opener.
		// This is more specific than the catch-all `UnexpectedToken` and
		// produces a `remove the unopened` suggestion. Only fires when an
		// expression was expected at `pos`; if the parser had already
		// consumed a complete expression, the trailing-input branch below
		// handles it instead.
		if expects_expression && !at_eof && is_goal
		{
			let ch = source[pos..].chars().next().unwrap_or('\0');
			if ch == ')' || ch == ']' || ch == '}'
			{
				let end = pos + ch.len_utf8();
				self.skip(pos, end);
				return Analysis::Diagnosed(
					make_unopened_delimiter(ch, pos),
					Repair::Skip { end }
				);
			}
		}

		// Pattern: end of input from all_consuming → trailing input.
		if site.site == Site::TrailingInput
			&& expectations.contains(&Expectation::EndOfInput)
			&& !at_eof
		{
			self.trailing = true;
			return Analysis::Diagnosed(self.trailing_input(pos), Repair::Fix);
		}

		// Catch-all: unexpected token or EOF.
		let diagnostic = if at_eof
		{
			Diagnostic {
				kind: DiagnosticKind::UnexpectedEof,
				span: SourceSpan {
					start: pos,
					end: pos
				},
				message: text!(
					catalog::UNEXPECTED,
					found = Value::phrase(text!(catalog::END_OF_INPUT))
				),
				related: vec![],
				suggestions: vec![]
			}
		}
		else
		{
			let (start, end, token) = unexpected_token(source, pos);
			Diagnostic {
				kind: DiagnosticKind::UnexpectedToken,
				span: SourceSpan { start, end },
				message: text!(
					catalog::UNEXPECTED_TOKEN,
					token = Value::code(token.to_string())
				),
				related: vec![],
				suggestions: vec![]
			}
		};
		Analysis::Diagnosed(diagnostic, Repair::Stop)
	}

	/// Diagnose a call of `highest` or `lowest` that lacks the `,` between two
	/// arguments, or after its only argument, or that has a trailing comma.
	///
	/// # Parameters
	/// - `site`: The failure.
	/// - `at_eof`: Whether the failure is at the end of the input.
	///
	/// # Returns
	/// The analysis, if the failure is one of these.
	fn incomplete_call(
		&mut self,
		site: &FailureSite<'src>,
		at_eof: bool
	) -> Option<Analysis>
	{
		let source = self.source;
		let pos = site.position();
		match site.site
		{
			Site::TrailingComma =>
			{
				let close = source.len()
					- source[pos + 1..]
						.trim_start_matches(is_token_space)
						.len();
				// Only a `)` belongs to a call, whose later fixes may
				// supersede this one; a `]` closes a list of values.
				let item = if source[close..].starts_with(')')
				{
					self.trailing_comma = Some((close, self.fixes.len()));
					"argument"
				}
				else
				{
					"value"
				};
				Some(Analysis::Diagnosed(
					make_trailing_comma(pos, close, item),
					Repair::Fix
				))
			},
			Site::Comma {
				opener,
				lone: Some(lone)
			} =>
			{
				let diagnostic = make_lone_argument(source, lone, opener, pos);
				// The fix replaces the whole call, and so supersedes any fix
				// that renamed it, or that removed a trailing comma before its
				// `)`.
				if let Some(index) = self.renames.remove(&lone.call)
				{
					self.supersede(index, lone.call);
				}
				if let Some((close, index)) = self.trailing_comma
					&& close == pos
				{
					self.trailing_comma = None;
					self.supersede(index, lone.argument.end);
				}
				let repair = if lone.dice
				{
					Repair::Keep
				}
				else
				{
					Repair::Unwrap
				};
				Some(Analysis::Diagnosed(diagnostic, repair))
			},
			// Only the first argument lacks its `,` at the end of the input,
			// since after a later one the `)` is missing instead, so supply
			// a second argument too.
			Site::Comma { opener, .. } if at_eof => Some(Analysis::Compound(
				Compound::new(Shape::SecondArgument, opener, pos)
			)),
			Site::Comma { .. } if begins_operand(&source[pos..]) =>
			{
				let (last, last_pos) = self.preceding(pos)?;
				// The `,` follows the argument, unless a fix supplied the end
				// of the argument after its last token in the source, e.g.,
				// the predicate of a reroll or explode clause, which the `,`
				// follows too.
				let after = last_pos + last.len_utf8();
				let after = match self.fixes.last()
				{
					Some(edit) if edit.span.start > after => pos,
					_ => after
				};
				Some(Analysis::Diagnosed(
					make_missing_comma(source, after, pos),
					Repair::Fix
				))
			},
			_ => None
		}
	}

	/// Diagnose a reroll or explode clause that lacks its predicate, an
	/// operand of its predicate, its range operator, or the `time` or `times`
	/// of its limit. The site says which kind of clause it is, and the
	/// [goal](Site::Goal) of an operand of a reroll or explode says so too.
	/// The context of the operand tells which operand it is, the threshold of
	/// a comparison, or the start or the end of a range, if the failure lies
	/// at its start; otherwise, the failure lies after the operand's sign, and
	/// the token before the sign tells: a comparator, `in`, or a range
	/// operator.
	///
	/// # Parameters
	/// - `site`: The failure.
	/// - `at_eof`: Whether the failure is at the end of the input.
	///
	/// # Returns
	/// The diagnostic, if the failure is one of these, whose fix the
	/// [repair](Repair::Fix) of the failure supplies.
	fn incomplete_predicated(
		&mut self,
		site: &FailureSite<'src>,
		at_eof: bool
	) -> Option<Diagnostic>
	{
		let source = self.source;
		let pos = site.position();
		let kind = match site.site
		{
			Site::Predicate { kind, .. }
			| Site::RangeOperator { kind }
			| Site::Times { kind, .. }
			| Site::Goal {
				operand: Some(kind),
				..
			} => kind,
			_ => return None
		};
		let (last, last_pos) = self.preceding(pos)?;
		let before_end = last_pos + last.len_utf8();
		let diagnostic =
			match site.site
			{
				Site::Predicate { threshold, .. } => make_missing_predicate(
					source, kind, threshold, before_end, pos
				),
				Site::RangeOperator { .. } =>
				{
					make_missing_range_operator(source, kind, pos, at_eof)
				},
				Site::Times { singular, .. } => make_missing_times(
					source, kind, before_end, pos, at_eof, singular
				),
				_ =>
				{
					// The token before the operand, past its sign, if any.
					let before = source[..pos].trim_end_matches(is_token_space);
					let signed = before.ends_with('-');
					let before = if signed
					{
						before[..before.len() - 1]
							.trim_end_matches(is_token_space)
					}
					else
					{
						before
					};
					// The context of the operand tells which it is, if the
					// failure lies at its start. Otherwise, the failure lies
					// after its sign, and the token before the sign tells.
					let within = |label: &'static str| {
						site.error.errors.iter().any(|(_, kind)| {
							*kind == NomErrorKind::Context(label)
						})
					};
					let threshold = ClausePart::Threshold;
					let tokens = [
						("..=", ClausePart::RangeEnd),
						("..", ClausePart::RangeEnd),
						("<=", threshold),
						(">=", threshold),
						("!=", threshold),
						("≤", threshold),
						("≥", threshold),
						("≠", threshold),
						("<", threshold),
						(">", threshold),
						("=", threshold),
						("in", ClausePart::RangeStart)
					];
					let token = tokens
						.into_iter()
						.find(|(token, _)| before.ends_with(token));
					let contexts = kind.contexts();
					let part = if within(contexts.threshold)
					{
						threshold
					}
					else if within(contexts.range_start)
					{
						ClausePart::RangeStart
					}
					else if within(contexts.range_end)
					{
						ClausePart::RangeEnd
					}
					else
					{
						// Only a fix supplies the token before an operand: the
						// operator before the end of a range.
						token.map_or(ClausePart::RangeEnd, |(_, part)| part)
					};
					// Name the token before the operand only if it belongs to
					// the operand, and so is not one that a fix supplied.
					let token = token.filter(|(_, of)| *of == part).map(
						|(token, _)| SourceSpan {
							start: before.len() - token.len(),
							end: before.len()
						}
					);
					make_missing_operand(
						source,
						kind,
						part,
						token,
						token_span(source, pos, at_eof),
						pos,
						signed
					)
				}
			};
		Some(diagnostic)
	}

	/// Detect a bare identifier at the position of a failure where an
	/// expression or a formal parameter was expected. The user almost
	/// certainly forgot to wrap it in `{}`, or wrote a formal parameter or a
	/// local binding as the language once did, without braces, e.g., `x, y: x
	/// + y` or `x@(3D6)`. A formal parameter or a local binding is wrapped
	/// whole; a variable may instead be split before a `d` or `D`, e.g., `xD6`.
	///
	/// # Parameters
	/// - `pos`: The position of the identifier.
	/// - `place`: Where the identifier lies.
	///
	/// # Returns
	/// A `BareIdentifier` diagnostic, if the text at `pos` is a [bare
	/// word](crate::parser::bare_word), and the byte offset of the end of the
	/// name that its first suggestion makes.
	fn bare_identifier_at(
		&mut self,
		pos: usize,
		place: Place
	) -> Option<(Diagnostic, usize)>
	{
		let ident_end = self.bare_word_end(pos)?;
		let name = self.source[pos..ident_end].trim_end_matches(is_token_space);
		// No name may begin with `#`, so bracing one would fix nothing.
		if name.is_empty() || name.starts_with('#')
		{
			return None;
		}
		// The identifier may have swallowed inline whitespace after the name,
		// which both fixes leave where it is, e.g., `{hello} * 3`.
		let name_end = pos + name.len();
		let mut suggestions = Vec::new();

		// A formal parameter precedes a `,` or `:`, and the name of a local
		// binding precedes its `@`.
		let follows =
			self.source[name_end..].trim_start_matches(is_token_space);
		let what = match place
		{
			Place::Parameters => "parameter",
			Place::Start if follows.starts_with([',', ':']) => "parameter",
			_ if follows.starts_with('@') => "binding",
			_ => "variable"
		};

		// Check if a variable contains `d`/`D` — if so, offer both a split
		// fix (e.g., `{x}D6`) and a whole-variable fix (e.g., `{xD6}`). The
		// split fix leaves the whitespace before the `d` outside the braces,
		// e.g., `{abc} d6`. A word that begins with `explode`, e.g.,
		// `explodehighest`, begins with the keyword, whose `d` is no dice
		// operator, so it is never split.
		let split_pos = name.char_indices().find(|&(i, c)| {
			what == "variable"
				&& !name.starts_with("explode")
				&& (c == 'd' || c == 'D')
				&& i > 0
				&& name[..i].starts_with(is_bare_word_start)
		});
		let prefix =
			split_pos.map(|(i, _)| name[..i].trim_end_matches(is_token_space));
		if let Some(prefix) = prefix
		{
			suggestions.push(Suggestion {
				description: text!(
					catalog::FIX_WRAP_IN_BRACES,
					name = Value::code(canonical_name(prefix).into_owned())
				),
				edits: vec![
					insertion(pos, "{"),
					insertion(pos + prefix.len(), "}"),
				]
			});
		}
		// Always offer wrapping the whole identifier.
		suggestions.push(Suggestion {
			description: text!(
				*match what
				{
					"parameter" => &catalog::FIX_USE_AS_PARAMETER_NAME,
					"binding" => &catalog::FIX_USE_AS_BINDING_NAME,
					_ => &catalog::FIX_USE_AS_VARIABLE_NAME
				},
				name = Value::code(canonical_name(name).into_owned())
			),
			edits: vec![insertion(pos, "{"), insertion(name_end, "}")]
		});

		// Use the first (most specific) suggestion's description for the
		// message. If there's a `d`/`D` split, the bare name is the prefix.
		// Text shows the name that the braced fix would denote, e.g., not the
		// U+00A0 NO-BREAK SPACE that the fix braces after `hit points`.
		let bare_name = prefix.unwrap_or(name);
		let end = pos + bare_name.len();
		Some((
			Diagnostic {
				kind: DiagnosticKind::BareIdentifier,
				span: SourceSpan {
					start: pos,
					end: name_end
				},
				message: text!(
					*match what
					{
						"parameter" => &catalog::BARE_PARAMETER,
						"binding" => &catalog::BARE_BINDING,
						_ => &catalog::BARE_VARIABLE
					},
					name = Value::code(canonical_name(bare_name).into_owned()),
					braces = Value::code("{}")
				),
				related: vec![],
				suggestions
			},
			end
		))
	}

	/// Detect an incomplete parameter definition, where formal parameters lack
	/// their `:`, and offer to complete it. Only two or more formal parameters
	/// can lack their `:`, since a lone braced name without one begins the
	/// body instead.
	///
	/// # Parameters
	/// - `pos`: The position of the failure.
	///
	/// # Returns
	/// An `IncompleteParameterDefinition` analysis, if the pattern matches.
	fn incomplete_parameters(&self, pos: usize) -> Option<Analysis>
	{
		let source = self.source;
		// The formal parameters lie before `pos`, past any delimiters that
		// earlier fixes discarded. Earlier fixes may have edited them, e.g.,
		// by bracing bare names, so edit them likewise.
		let start = self.skipped.map_or(0, |(_, end)| end);
		let mut edits = self
			.fixes
			.iter()
			.filter(|edit| start <= edit.span.start && edit.span.end <= pos)
			.map(|edit| {
				replacement(
					edit.span.start - start,
					edit.span.end - start,
					&edit.replacement
				)
			})
			.collect::<Vec<_>>();
		edits.sort_by_key(|edit| (edit.span.start, edit.span.end));
		let params = apply(&source[start..pos], &edits);
		if params.trim_matches(is_token_space).is_empty()
		{
			return None;
		}
		// The formal parameters end before any whitespace before `pos`, where
		// the `:` belongs.
		let end =
			start + source[start..pos].trim_end_matches(is_token_space).len();

		let trailing = source[pos..].trim_start_matches(is_token_space);
		// The start of the trailing content, past any whitespace after `pos`.
		let trailing_start = source.len() - trailing.len();

		// Try incorporating trailing content as the body. Only use it if the
		// result actually parses; otherwise fall back to a placeholder, which
		// supplants the trailing content. This parses the source once more, but
		// only once, since the formal parameters fail only once.
		let trailing_works = !trailing.is_empty() && {
			let mut candidate = params;
			candidate.push_str(": ");
			candidate.push_str(trailing);
			Parser::parse(&candidate).is_ok()
		};
		let suggestion = if trailing_works
		{
			Suggestion {
				description: text!(catalog::FIX_COMPLETE_PARAMETERS),
				edits: vec![replacement(end, trailing_start, ": ")]
			}
		}
		else
		{
			Suggestion {
				description: text!(catalog::FIX_COMPLETE_PARAMETERS),
				edits: vec![Edit {
					span: SourceSpan {
						start: end,
						end: source.len()
					},
					replacement: ": 0".into(),
					placeholders: vec![Placeholder {
						span: SourceSpan { start: 2, end: 3 },
						description: text!(catalog::PHRASE_EXPRESSION),
						valid_kinds: OPERAND_KINDS
					}]
				}]
			}
		};
		let diagnostic = Diagnostic {
			kind: DiagnosticKind::IncompleteParameterDefinition,
			span: SourceSpan { start, end },
			message: text!(
				catalog::EXPECTED_PARAMETERS_BODY,
				colon = Value::code(":")
			),
			related: vec![],
			suggestions: vec![suggestion]
		};
		Some(
			if trailing_works
			{
				Analysis::Diagnosed(diagnostic, Repair::Fix)
			}
			else
			{
				Analysis::Supplanting(diagnostic)
			}
		)
	}

	/// Create a diagnostic for trailing input after a complete function. The
	/// fix removes the trailing input and the whitespace before it, but not
	/// text that an earlier fix inserted.
	///
	/// # Parameters
	/// - `pos`: The byte offset of the trailing input.
	///
	/// # Returns
	/// A diagnostic with a `TrailingInput` kind.
	fn trailing_input(&self, pos: usize) -> Diagnostic
	{
		let source = self.source;
		let kept = self.fixes.iter().map(|edit| edit.span.end).fold(
			source[..pos].trim_end_matches(is_token_space).len(),
			usize::max
		);
		Diagnostic {
			kind: DiagnosticKind::TrailingInput,
			span: SourceSpan {
				start: pos,
				end: source.len()
			},
			message: text!(
				catalog::UNEXPECTED_AFTER_EXPRESSION,
				token =
					Value::code(unexpected_token(source, pos).2.to_string())
			),
			related: vec![],
			suggestions: vec![Suggestion {
				description: text!(catalog::FIX_REMOVE_TRAILING_INPUT),
				edits: vec![replacement(kept, source.len(), "")]
			}]
		}
	}
}

impl<'src> Recovery<'src> for Doctor<'src>
{
	fn repair(&mut self, site: &FailureSite<'src>) -> Repair
	{
		if self.state == State::Supplanted
		{
			return Repair::Stop;
		}
		if let Some(compound) = &mut self.compound
		{
			if compound.absorbs(site)
			{
				return Repair::Fix;
			}
			self.finish_compound();
		}
		if let Site::UngroupedCall { operand } = site.site
		{
			self.wrap(site.position(), operand);
			return Repair::Fix;
		}
		if self.close_wrap(site)
		{
			return Repair::Fix;
		}
		// The faces of the dice expression that a fix supplied before a
		// misplaced `drop` fail at once, and the fix already accounts for them.
		if let Some(drop_pos) = self.reread.take()
			&& site.site == Site::Faces
			&& self
				.preceding(site.position())
				.is_some_and(|(_, operator)| operator == drop_pos)
		{
			return Repair::Reread;
		}
		// Likewise, the dice operator after the operand that a fix supplied
		// before a misplaced `keep`, `reroll`, or `explode` fails at once, at
		// the verb.
		if let Some(verb_pos) = self.misplaced_clause.take()
			&& site.site == Site::DiceOperator
			&& site.position() == verb_pos
		{
			return Repair::Fix;
		}
		match self.analyze(site)
		{
			Analysis::Diagnosed(diagnostic, repair) =>
			{
				if repair == Repair::Stop
				{
					self.state = State::Unfixable;
				}
				self.record(diagnostic);
				repair
			},
			Analysis::Supplanting(diagnostic) =>
			{
				self.state = State::Supplanted;
				self.record(diagnostic);
				Repair::Fix
			},
			Analysis::Compound(compound) =>
			{
				self.compound = Some(compound);
				Repair::Fix
			}
		}
	}
}

////////////////////////////////////////////////////////////////////////////////
//                              Fix generation.                               //
////////////////////////////////////////////////////////////////////////////////

/// Apply edits to a source.
///
/// # Parameters
/// - `source`: The source.
/// - `edits`: The edits, in ascending order of position. They must not overlap,
///   though insertions may abut.
///
/// # Returns
/// The source with the edits applied.
///
/// # Panics
/// If an edit's [span](Edit::span) is out of bounds or does not fall on
/// character boundaries of `source`.
fn apply(source: &str, edits: &[Edit]) -> String
{
	let mut corrected = String::with_capacity(source.len());
	let mut copied = 0;
	for edit in edits
	{
		corrected.push_str(&source[copied..edit.span.start]);
		corrected.push_str(&edit.replacement);
		copied = edit.span.end;
	}
	corrected.push_str(&source[copied..]);
	corrected
}

/// Create an [edit](Edit) that inserts text, with no placeholders.
///
/// # Parameters
/// - `pos`: The byte offset at which to insert.
/// - `text`: The text to insert.
///
/// # Returns
/// The edit.
fn insertion(pos: usize, text: &str) -> Edit { replacement(pos, pos, text) }

/// Create an [edit](Edit) that replaces a region with text, with no
/// placeholders.
///
/// # Parameters
/// - `start`: The byte offset of the start of the region.
/// - `end`: The byte offset of the end of the region.
/// - `text`: The replacement text, or `""` to delete the region.
///
/// # Returns
/// The edit.
fn replacement(start: usize, end: usize, text: &str) -> Edit
{
	Edit {
		span: SourceSpan { start, end },
		replacement: text.to_string(),
		placeholders: vec![]
	}
}

/// Answer the unexpected token at or after a position, past any [whitespace
/// between tokens](is_token_space), to show in a message. The token is the
/// text up to the next whitespace, but at least one character. Whitespace
/// that may not separate tokens, e.g., U+00A0 NO-BREAK SPACE, is a token by
/// itself, and is shown by its code point, e.g., `U+00A0`, since it would be
/// invisible.
///
/// # Parameters
/// - `source`: The source.
/// - `pos`: The byte offset of the position.
///
/// # Returns
/// The byte offsets of the start and end of the token, and the token as
/// shown, which is empty at the end of the source.
fn unexpected_token(source: &str, pos: usize) -> (usize, usize, Cow<'_, str>)
{
	let rest = source[pos..].trim_start_matches(is_token_space);
	let start = source.len() - rest.len();
	match rest.chars().next()
	{
		None => (start, start, Cow::Borrowed("")),
		Some(c) if c.is_whitespace() =>
		{
			let token = format!("U+{:04X}", u32::from(c));
			(start, start + c.len_utf8(), Cow::Owned(token))
		},
		Some(c) =>
		{
			let len = rest[c.len_utf8()..]
				.find(char::is_whitespace)
				.map_or(rest.len(), |i| c.len_utf8() + i);
			(start, start + len, Cow::Borrowed(&rest[..len]))
		}
	}
}

/// Find the stray whitespace of a source: each character of whitespace outside
/// of braces that may not [separate tokens](is_token_space), e.g., U+00A0
/// NO-BREAK SPACE, which text pasted from a word processor often carries.
/// Inside braces, any whitespace belongs to the name. The name of a variable
/// whose `}` is missing ends at the next brace or the end of the source, or
/// where the doctor [breaks](unclosed_name_ends) it, if it does, since the
/// text after the break lies between tokens. The scan takes time linear in the
/// length of the source.
///
/// # Parameters
/// - `source`: The source.
///
/// # Returns
/// The byte offsets of the start and end of each character of stray
/// whitespace, in order.
fn stray_whitespace(source: &str) -> Vec<(usize, usize)>
{
	let mut strays = Vec::new();
	let mut at = 0;
	while let Some(c) = source[at..].chars().next()
	{
		if c == '{'
		{
			let opened = at + 1;
			let end = source[opened..]
				.find(['{', '}'])
				.map_or(source.len(), |i| opened + i);
			at = if source[end..].starts_with('}')
			{
				end + 1
			}
			else
			{
				let name = source[opened..end].trim_start();
				match unclosed_name_ends(name)
				{
					[Some(length), _] => end - name.len() + length,
					_ => end
				}
			};
			continue;
		}
		if c.is_whitespace() && !is_token_space(c)
		{
			strays.push((at, at + c.len_utf8()));
		}
		at += c.len_utf8();
	}
	strays
}

/// The shape of a [compound fix](Compound): the construct whose contents it
/// supplies.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum Shape
{
	/// A group or the expression of a binding, after its `(`: `0)`.
	Group,

	/// A range, after its `[`: `0:0]`.
	Range,

	/// Custom faces, after their `[`: `0]`.
	CustomFaces,

	/// A variable, after its `{`: `x}`.
	Variable,

	/// The end of a range, after its `:`: `0]`.
	RangeEnd,

	/// The arguments of a call, after its `(`: `0, 0)`.
	Arguments,

	/// An argument of a call, after a `,`: `0)`.
	Argument,

	/// The second argument of a call, after its first, at the end of the
	/// input: `, 0)`.
	SecondArgument
}

/// A [token](Token) that a [compound fix](Compound) may supply, and the
/// [site](Site) of the failure at which the parser needs it.
#[derive(Debug)]
struct Token
{
	/// The text of the token.
	text: &'static str,

	/// Whether the parser needs the token at the specified site.
	needed_at: fn(Site) -> bool,

	/// The description and valid kinds of the placeholder that the token is,
	/// if any.
	placeholder: Option<(Text, &'static [Text])>
}

impl Token
{
	/// An operand, needed at a [goal](Site::Goal).
	///
	/// # Parameters
	/// - `description`: The description of the placeholder.
	///
	/// # Returns
	/// The token.
	const fn operand(description: &'static Message) -> Self
	{
		Self {
			text: "0",
			needed_at: |site| matches!(site, Site::Goal { .. }),
			placeholder: Some((Text::fixed(description), OPERAND_KINDS))
		}
	}

	/// The `,` between the arguments of a call, needed at a
	/// [comma](Site::Comma).
	const COMMA: Self = Self {
		text: ", ",
		needed_at: |site| matches!(site, Site::Comma { .. }),
		placeholder: None
	};

	/// A closing delimiter, needed at a [closer](Site::Closer).
	///
	/// # Parameters
	/// - `text`: The delimiter.
	///
	/// # Returns
	/// The token.
	const fn closer(text: &'static str) -> Self
	{
		Self {
			text,
			needed_at: |site| matches!(site, Site::Closer { .. }),
			placeholder: None
		}
	}
}

impl Shape
{
	/// Answer the tokens that a compound fix of this shape supplies, in order.
	///
	/// # Returns
	/// The tokens.
	fn tokens(self) -> &'static [Token]
	{
		const GROUP: &[Token] = &[
			Token::operand(&catalog::PHRASE_EXPRESSION),
			Token::closer(")")
		];
		const RANGE: &[Token] = &[
			Token::operand(&catalog::PHRASE_RANGE_START),
			Token {
				text: ":",
				needed_at: |site| matches!(site, Site::Colon { .. }),
				placeholder: None
			},
			Token::operand(&catalog::PHRASE_RANGE_END),
			Token::closer("]")
		];
		const CUSTOM_FACES: &[Token] = &[
			Token {
				text: "0",
				needed_at: |site| matches!(site, Site::FaceValue { .. }),
				placeholder: Some((
					Text::fixed(&catalog::PHRASE_FACE_VALUE),
					&[INTEGER_KIND]
				))
			},
			Token::closer("]")
		];
		const VARIABLE: &[Token] = &[
			Token {
				text: "x",
				needed_at: |site| matches!(site, Site::VariableName { .. }),
				placeholder: Some((
					Text::fixed(&catalog::IDENTIFIER),
					&[Text::fixed(&catalog::IDENTIFIER)]
				))
			},
			Token::closer("}")
		];
		const RANGE_END: &[Token] = &[
			Token::operand(&catalog::PHRASE_RANGE_END),
			Token::closer("]")
		];
		const ARGUMENTS: &[Token] = &[
			Token::operand(&catalog::PHRASE_ARGUMENT),
			Token::COMMA,
			Token::operand(&catalog::PHRASE_ARGUMENT),
			Token::closer(")")
		];
		const ARGUMENT: &[Token] = &[
			Token::operand(&catalog::PHRASE_ARGUMENT),
			Token::closer(")")
		];
		const SECOND_ARGUMENT: &[Token] = &[
			Token::COMMA,
			Token::operand(&catalog::PHRASE_ARGUMENT),
			Token::closer(")")
		];
		match self
		{
			Shape::Group => GROUP,
			Shape::Range => RANGE,
			Shape::CustomFaces => CUSTOM_FACES,
			Shape::Variable => VARIABLE,
			Shape::RangeEnd => RANGE_END,
			Shape::Arguments => ARGUMENTS,
			Shape::Argument => ARGUMENT,
			Shape::SecondArgument => SECOND_ARGUMENT
		}
	}

	/// Answer what a compound fix of this shape supplies, when it supplies
	/// only the specified number of its tokens, because the source supplies
	/// the rest.
	///
	/// # Parameters
	/// - `supplied`: The number of tokens supplied.
	///
	/// # Returns
	/// A description of the supplied tokens.
	fn what(self, supplied: usize) -> Text
	{
		Text::fixed(match (self, supplied)
		{
			(Shape::Group, _) => &catalog::PHRASE_EXPRESSION,
			(Shape::Range, 1) => &catalog::PHRASE_RANGE_START,
			(Shape::Range, _) => &catalog::PHRASE_RANGE_START_AND_END,
			(Shape::CustomFaces, _) => &catalog::PHRASE_FACE_VALUE,
			(Shape::Variable, _) => &catalog::IDENTIFIER,
			(Shape::RangeEnd, _) => &catalog::PHRASE_RANGE_END,
			(Shape::Arguments, 1) | (Shape::Argument, _) =>
			{
				&catalog::PHRASE_ARGUMENT
			},
			(Shape::Arguments, _) => &catalog::PHRASE_ARGUMENTS,
			(Shape::SecondArgument, _) => &catalog::PHRASE_SECOND_ARGUMENT
		})
	}
}

/// A fix that supplies the missing contents of a delimited construct, and
/// perhaps its closing delimiter, e.g., `0)` after `(`. The parser needs the
/// tokens of the fix one at a time, each at a failure at the same position;
/// the fix supplies only those tokens that the parser needs, since the source
/// may supply the rest, e.g., the `)` of `( )`.
#[derive(Debug)]
struct Compound
{
	/// The shape of the fix.
	shape: Shape,

	/// The byte offset of the opening delimiter of the construct.
	opener_pos: usize,

	/// The byte offset at which the fix inserts its tokens.
	at: usize,

	/// The number of tokens supplied so far.
	supplied: usize
}

impl Compound
{
	/// Begin a compound fix, supplying its first token.
	///
	/// # Parameters
	/// - `shape`: The shape of the fix.
	/// - `opener_pos`: The byte offset of the opening delimiter.
	/// - `at`: The byte offset of the failure, where the fix inserts its
	///   tokens.
	///
	/// # Returns
	/// The fix.
	fn new(shape: Shape, opener_pos: usize, at: usize) -> Self
	{
		Self {
			shape,
			opener_pos,
			at,
			supplied: 1
		}
	}

	/// Supply the next token, if the parser needs it at the specified
	/// failure.
	///
	/// # Parameters
	/// - `site`: The failure.
	///
	/// # Returns
	/// `true` if the fix supplied the token, `false` otherwise.
	fn absorbs(&mut self, site: &FailureSite<'_>) -> bool
	{
		let absorbs = site.position() == self.at
			&& self
				.shape
				.tokens()
				.get(self.supplied)
				.is_some_and(|token| (token.needed_at)(site.site));
		if absorbs
		{
			self.supplied += 1;
		}
		absorbs
	}

	/// Answer the diagnostic of the fix, as supplied so far. If the fix
	/// supplied every token, it closes an unclosed delimiter; otherwise, it
	/// supplies only the missing contents of a closed one.
	///
	/// # Parameters
	/// - `source`: The source text.
	///
	/// # Returns
	/// The diagnostic.
	fn diagnostic(&self, source: &str) -> Diagnostic
	{
		let tokens = self.shape.tokens();
		let mut replacement = String::new();
		let mut placeholders = Vec::new();
		for token in &tokens[..self.supplied]
		{
			if let Some((description, valid_kinds)) = &token.placeholder
			{
				placeholders.push(Placeholder {
					span: SourceSpan {
						start: replacement.len(),
						end: replacement.len() + token.text.len()
					},
					description: description.clone(),
					valid_kinds
				});
			}
			replacement.push_str(token.text);
		}
		let edits = vec![Edit {
			span: SourceSpan {
				start: self.at,
				end: self.at
			},
			replacement,
			placeholders
		}];
		let opener = source[self.opener_pos..].chars().next().unwrap_or('(');
		let span = SourceSpan {
			start: self.opener_pos,
			end: self.opener_pos + opener.len_utf8()
		};
		if self.supplied == tokens.len()
		{
			let closer = tokens[tokens.len() - 1].text;
			let description = match self.shape
			{
				Shape::RangeEnd
				| Shape::Arguments
				| Shape::Argument
				| Shape::SecondArgument =>
				{
					text!(
						catalog::FIX_INSERT_AND_CLOSE,
						what = Value::phrase(self.shape.what(0)),
						closer = Value::code(closer)
					)
				},
				_ => text!(
					catalog::FIX_INSERT_AND_CLOSE,
					what =
						Value::phrase(Text::fixed(&catalog::PHRASE_EXPRESSION)),
					closer = Value::code(closer)
				)
			};
			Diagnostic {
				kind: DiagnosticKind::UnclosedDelimiter {
					opener,
					expected_closer: closer.chars().next().unwrap_or(')')
				},
				span,
				message: text!(
					catalog::EXPECTED_CLOSER,
					closer = Value::code(closer),
					opener = Value::code(opener.to_string())
				),
				related: vec![],
				suggestions: vec![Suggestion { description, edits }]
			}
		}
		else
		{
			let what = self.shape.what(self.supplied);
			let next = source[self.at..].chars().next().unwrap_or(' ');
			Diagnostic {
				kind: DiagnosticKind::MissingExpression { opener },
				span,
				message: text!(
					catalog::EXPECTED_BEFORE,
					what = Value::phrase(what.clone()),
					next = Value::code(next.to_string())
				),
				related: vec![],
				suggestions: vec![Suggestion {
					description: text!(
						catalog::FIX_INSERT,
						what = Value::phrase(what)
					),
					edits
				}]
			}
		}
	}
}

/// Create a diagnostic for an unclosed delimiter whose contents are complete.
/// The fix inserts the closing delimiter.
///
/// # Parameters
/// - `opener`: The opening delimiter character (e.g., `(`).
/// - `closer`: The expected closing delimiter character (e.g., `)`).
/// - `opener_pos`: The byte offset of the opening delimiter.
/// - `error_pos`: The byte offset where the error was detected.
///
/// # Returns
/// A diagnostic with an `UnclosedDelimiter` kind and a suggestion that
/// inserts the closing delimiter.
fn make_unclosed_delimiter(
	opener: char,
	closer: char,
	opener_pos: usize,
	error_pos: usize
) -> Diagnostic
{
	// The parser only raises a closer expectation after it has already
	// consumed the contents of the delimited construct. A construct without
	// contents is a [`Compound`] fix instead.
	Diagnostic {
		kind: DiagnosticKind::UnclosedDelimiter {
			opener,
			expected_closer: closer
		},
		span: SourceSpan {
			start: opener_pos,
			end: opener_pos + opener.len_utf8()
		},
		message: text!(
			catalog::EXPECTED_CLOSER,
			closer = Value::code(closer.to_string()),
			opener = Value::code(opener.to_string())
		),
		related: vec![],
		suggestions: vec![Suggestion {
			description: text!(
				catalog::FIX_INSERT_TOKEN,
				token = Value::code(closer.to_string())
			),
			edits: vec![insertion(error_pos, &closer.to_string())]
		}]
	}
}

/// Create a diagnostic for a variable whose `}` is missing. The fixes insert
/// the `}` at each place where the name may [break](unclosed_name_ends), the
/// more likely first, and then at the failure, which keeps the whole name as
/// written. A less likely break is offered only if no bare word follows its
/// break character, since the fix would not parse, e.g., `{hit}-points + 2`
/// for `{hit-points + 2`. Unless it is the only fix, the last is offered only
/// at the end of the input, since a brace follows the failure otherwise, and
/// only where the name holds no `)` or `]` that nothing in the name opened,
/// since the whole name would swallow the closing delimiter of a construct
/// around the variable, e.g., the `)` of `({x + 2)`.
///
/// # Parameters
/// - `source`: The source text.
/// - `opener_pos`: The byte offset of the `{`.
/// - `ends`: The byte offsets at which the name may break, the more likely
///   first.
/// - `error_pos`: The byte offset where the `}` was expected.
/// - `at_eof`: Whether `error_pos` is at the end of the input.
///
/// # Returns
/// A diagnostic with an `UnclosedDelimiter` kind and a suggestion for each
/// fix.
fn make_unclosed_brace(
	source: &str,
	opener_pos: usize,
	ends: &[usize],
	error_pos: usize,
	at_eof: bool
) -> Diagnostic
{
	let mut diagnostic =
		make_unclosed_delimiter('{', '}', opener_pos, error_pos);
	let whole = diagnostic.suggestions.pop();
	diagnostic.suggestions = ends
		.iter()
		.enumerate()
		.filter_map(|(i, &end)| {
			let mut after =
				source[end..].trim_start_matches(is_token_space).chars();
			let before = after.next().unwrap_or(' ');
			// A less likely break must not leave a bare word after the break
			// character, e.g., `points` in `{hit}-points + 2`.
			let bare = after
				.as_str()
				.trim_start_matches(is_token_space)
				.starts_with(is_bare_word_start);
			(i == 0 || !bare).then(|| Suggestion {
				description: text!(
					catalog::FIX_INSERT_TOKEN_BEFORE,
					token = Value::code("}"),
					before = Value::code(before.to_string())
				),
				edits: vec![insertion(end, "}")]
			})
		})
		.collect();
	if ends.is_empty()
		|| at_eof && !swallows_closer(&source[opener_pos + 1..error_pos])
	{
		diagnostic.suggestions.extend(whole);
	}
	diagnostic
}

/// Answer whether a name holds a `)` or `]` that nothing in the name opened.
///
/// # Parameters
/// - `name`: The name, as written.
///
/// # Returns
/// `true` if the name holds an unopened closing delimiter, `false` otherwise.
fn swallows_closer(name: &str) -> bool
{
	let (mut parentheses, mut brackets) = (0usize, 0usize);
	for c in name.chars()
	{
		let depth = match c
		{
			'(' | ')' => &mut parentheses,
			'[' | ']' => &mut brackets,
			_ => continue
		};
		if matches!(c, '(' | '[')
		{
			*depth += 1;
		}
		else if *depth == 0
		{
			return true;
		}
		else
		{
			*depth -= 1;
		}
	}
	false
}

/// Create a diagnostic for a missing right operand. Offers two suggestions:
/// inserting a placeholder operand, or dropping the operator.
///
/// # Parameters
/// - `source`: The source text.
/// - `operator`: The binary operator character (e.g., `+`).
/// - `op_pos`: The byte offset of the operator.
/// - `error_pos`: The byte offset where the right operand was expected.
///
/// # Returns
/// A diagnostic with a `MissingRightOperand` kind and two suggestions.
fn make_missing_right_operand(
	source: &str,
	operator: char,
	op_pos: usize,
	error_pos: usize
) -> Diagnostic
{
	// Suggestion 1: insert `0` at the error position, separated by a space
	// from the operator before it and from the token after it, but not from
	// a closing delimiter or separator, e.g., `(1 + 0)` for `(1 + )`.
	let before = &source[..error_pos];
	let after = &source[error_pos..];
	let mut operand = String::new();
	if !before.is_empty() && !before.ends_with(is_token_space)
	{
		operand.push(' ');
	}
	let placeholder_start = operand.len();
	operand.push('0');
	let placeholder_end = operand.len();
	if !after.is_empty()
		&& !after.starts_with(is_token_space)
		&& !after.starts_with([')', ']', '}', ',', ':'])
	{
		operand.push(' ');
	}

	// Suggestion 2: drop the operator, and the whitespace around it, keeping
	// a single space between the surviving neighbors, but none before a
	// closing delimiter or separator, e.g., `(1)` for `(1 + )`.
	let before_op = source[..op_pos].trim_end_matches(is_token_space);
	let rest = after.trim_start_matches(is_token_space);
	let separator = if !after.is_empty()
		&& !before_op.is_empty()
		&& !rest.starts_with([')', ']', '}', ',', ':'])
	{
		" "
	}
	else
	{
		""
	};

	Diagnostic {
		kind: DiagnosticKind::MissingRightOperand { operator },
		span: SourceSpan {
			start: op_pos,
			end: error_pos
		},
		message: text!(
			catalog::EXPECTED_OPERAND_AFTER,
			operator = Value::code(operator.to_string())
		),
		related: vec![],
		suggestions: vec![
			Suggestion {
				description: text!(
					catalog::FIX_INSERT_OPERAND_AFTER,
					operator = Value::code(operator.to_string())
				),
				edits: vec![Edit {
					span: SourceSpan {
						start: error_pos,
						end: error_pos
					},
					replacement: operand,
					placeholders: vec![Placeholder {
						span: SourceSpan {
							start: placeholder_start,
							end: placeholder_end
						},
						description: text!(catalog::PHRASE_OPERAND),
						valid_kinds: OPERAND_KINDS
					}]
				}]
			},
			Suggestion {
				description: text!(
					catalog::FIX_REMOVE_TOKEN,
					token = Value::code(operator.to_string())
				),
				edits: vec![replacement(
					before_op.len(),
					source.len() - rest.len(),
					separator
				)]
			},
		]
	}
}

/// Create a diagnostic for a missing left operand. Offers two suggestions:
/// inserting a placeholder operand, or dropping the operator.
///
/// # Parameters
/// - `source`: The source text.
/// - `operator`: The binary operator character at the start of the input.
/// - `op_pos`: The byte offset of the operator.
///
/// # Returns
/// A diagnostic with a `MissingLeftOperand` kind and two suggestions.
fn make_missing_left_operand(
	source: &str,
	operator: char,
	op_pos: usize
) -> Diagnostic
{
	// Suggestion 2 drops the operator and the whitespace after it.
	let op_end = op_pos + operator.len_utf8();
	let after_op = source[op_end..].trim_start_matches(is_token_space);

	Diagnostic {
		kind: DiagnosticKind::MissingLeftOperand { operator },
		span: SourceSpan {
			start: op_pos,
			end: op_end
		},
		message: text!(
			catalog::EXPECTED_OPERAND_BEFORE,
			operator = Value::code(operator.to_string())
		),
		related: vec![],
		suggestions: vec![
			Suggestion {
				description: text!(
					catalog::FIX_INSERT_OPERAND_BEFORE,
					operator = Value::code(operator.to_string())
				),
				edits: vec![Edit {
					span: SourceSpan {
						start: op_pos,
						end: op_pos
					},
					replacement: "0 ".into(),
					placeholders: vec![Placeholder {
						span: SourceSpan { start: 0, end: 1 },
						description: text!(catalog::PHRASE_OPERAND),
						valid_kinds: OPERAND_KINDS
					}]
				}]
			},
			Suggestion {
				description: text!(
					catalog::FIX_REMOVE_TOKEN,
					token = Value::code(operator.to_string())
				),
				edits: vec![replacement(
					op_pos,
					source.len() - after_op.len(),
					""
				)]
			},
		]
	}
}

/// Create a diagnostic for a comma in the formal parameters that another
/// comma or the `:` follows. The fix removes the comma, and the whitespace
/// after it.
///
/// # Parameters
/// - `comma`: The byte offset of the comma.
/// - `next`: The byte offset of the `,` or `:` that follows the comma.
///
/// # Returns
/// A diagnostic with a `MissingParameter` kind and a suggestion that removes
/// the comma.
fn make_missing_parameter(comma: usize, next: usize) -> Diagnostic
{
	Diagnostic {
		kind: DiagnosticKind::MissingParameter,
		span: SourceSpan {
			start: comma,
			end: comma + 1
		},
		message: text!(
			catalog::EXPECTED_PARAMETER_AFTER,
			comma = Value::code(",")
		),
		related: vec![],
		suggestions: vec![Suggestion {
			description: text!(
				catalog::FIX_REMOVE_TOKEN,
				token = Value::code(",")
			),
			edits: vec![replacement(comma, next, "")]
		}]
	}
}

/// Create a diagnostic for missing dice faces after `d`/`D`. The fix inserts
/// `6` as a placeholder face count immediately after the dice operator.
///
/// # Parameters
/// - `source`: The source text.
/// - `d_pos`: The byte offset of the `d`/`D` operator.
///
/// # Returns
/// A diagnostic with a `MissingDiceFaces` kind and a suggestion with a
/// placeholder for the face count.
fn make_missing_dice_faces(source: &str, d_pos: usize) -> Diagnostic
{
	// Insert `6` as a default face count right after the `d`/`D`, preserving
	// any whitespace between the operator and the error.
	let insert_pos = d_pos + 1;
	Diagnostic {
		kind: DiagnosticKind::MissingDiceFaces,
		span: SourceSpan {
			start: d_pos,
			end: d_pos + 1
		},
		message: text!(
			catalog::EXPECTED_FACE_COUNT_AFTER,
			operator = Value::code(source[d_pos..d_pos + 1].to_string())
		),
		related: vec![],
		suggestions: vec![Suggestion {
			description: text!(
				catalog::FIX_INSERT,
				what = Value::phrase(text!(catalog::PHRASE_FACE_COUNT))
			),
			edits: vec![Edit {
				span: SourceSpan {
					start: insert_pos,
					end: insert_pos
				},
				replacement: "6".into(),
				placeholders: vec![Placeholder {
					span: SourceSpan { start: 0, end: 1 },
					description: text!(catalog::PHRASE_FACE_COUNT),
					valid_kinds: FACE_COUNT_KINDS
				}]
			}]
		}]
	}
}

/// Create a diagnostic for a `-` that begins a value, but that no digits
/// follow: standard faces, a face of custom dice, or a value of the list of a
/// reroll or explode clause. Where no value follows the sign, the fix inserts
/// placeholder digits just after it, which the sign must abut, e.g., `4d-6` for
/// `4d-` and `3D[1, -0]` for `3D[1, -]`; where digits follow it after
/// whitespace, e.g., `3D[1, - 2]`, there is no fix.
///
/// # Parameters
/// - `sign`: The byte offset of the `-`.
/// - `digits`: The placeholder digits that the fix inserts, if any.
///
/// # Returns
/// A diagnostic with a `DanglingSign` kind, and a suggestion that inserts the
/// digits, if any.
fn make_dangling_sign(sign: usize, digits: Option<&str>) -> Diagnostic
{
	let at = sign + 1;
	Diagnostic {
		kind: DiagnosticKind::DanglingSign,
		span: SourceSpan {
			start: sign,
			end: at
		},
		message: text!(catalog::EXPECTED_DIGITS_AFTER, sign = Value::code("-")),
		related: vec![],
		suggestions: digits
			.map(|digits| Suggestion {
				description: text!(
					catalog::FIX_INSERT,
					what = Value::phrase(text!(catalog::VALID_KIND_DIGITS))
				),
				edits: vec![Edit {
					span: SourceSpan { start: at, end: at },
					replacement: digits.into(),
					placeholders: vec![Placeholder {
						span: SourceSpan {
							start: 0,
							end: digits.len()
						},
						description: text!(catalog::VALID_KIND_DIGITS),
						valid_kinds: DIGITS_KINDS
					}]
				}]
			})
			.into_iter()
			.collect()
	}
}

/// Create a diagnostic for a drop, keep, reroll, or explode clause that follows
/// something other than a dice expression. After an operand, which the parser
/// read as the count of a dice expression, the fix inserts placeholder faces
/// after the operand, e.g., `3D6 drop lowest` for `3 drop lowest`, whose `d`
/// of `drop` the parser read as the dice operator, or a dice operator and
/// placeholder faces, e.g., `3D6 keep lowest` for `3 keep lowest`. Otherwise,
/// it inserts a placeholder dice expression before the verb, e.g., `1 + 1D6
/// drop lowest` for `1 + drop lowest`.
///
/// # Parameters
/// - `source`: The source.
/// - `verb_pos`: The byte offset of the verb.
/// - `verb`: The verb, `drop`, `keep`, `reroll`, or `explode`.
/// - `after_operand`: Whether an operand precedes the verb.
///
/// # Returns
/// A diagnostic with a `MisplacedDropClause`, `MisplacedKeepClause`,
/// `MisplacedRerollClause`, or `MisplacedExplodeClause` kind and a suggestion
/// with a placeholder for the faces or the dice expression.
fn make_misplaced_clause(
	source: &str,
	verb_pos: usize,
	verb: &'static str,
	after_operand: bool
) -> Diagnostic
{
	let kind = match verb
	{
		"drop" => DiagnosticKind::MisplacedDropClause,
		"keep" => DiagnosticKind::MisplacedKeepClause,
		"reroll" => DiagnosticKind::MisplacedRerollClause,
		_ => DiagnosticKind::MisplacedExplodeClause
	};
	let edit = if after_operand
	{
		// Separate the faces from `drop`, unless whitespace already does.
		let operand_end =
			source[..verb_pos].trim_end_matches(is_token_space).len();
		Edit {
			span: SourceSpan {
				start: operand_end,
				end: operand_end
			},
			replacement: if operand_end == verb_pos { "D6 " } else { "D6" }
				.into(),
			placeholders: vec![Placeholder {
				span: SourceSpan { start: 1, end: 2 },
				description: text!(catalog::PHRASE_FACE_COUNT),
				valid_kinds: FACE_COUNT_KINDS
			}]
		}
	}
	else
	{
		// Separate the dice expression from a `-` just before it, which
		// would otherwise make its count a negative constant.
		let separator = if source[..verb_pos].ends_with('-')
		{
			" "
		}
		else
		{
			""
		};
		Edit {
			span: SourceSpan {
				start: verb_pos,
				end: verb_pos
			},
			replacement: format!("{}1D6 ", separator),
			placeholders: vec![Placeholder {
				span: SourceSpan {
					start: separator.len(),
					end: separator.len() + 3
				},
				description: text!(catalog::DICE_EXPRESSION),
				valid_kinds: DICE_KINDS
			}]
		}
	};
	Diagnostic {
		kind,
		span: SourceSpan {
			start: verb_pos,
			end: verb_pos + verb.len()
		},
		message: text!(
			catalog::VERB_MUST_FOLLOW_DICE,
			verb = Value::code(verb)
		),
		related: vec![],
		suggestions: vec![Suggestion {
			description: text!(
				*match (after_operand, verb)
				{
					(true, "drop") => &catalog::FIX_INSERT_FACES_BEFORE,
					(true, _) => &catalog::FIX_INSERT_OPERATOR_AND_FACES_BEFORE,
					(false, _) => &catalog::FIX_INSERT_DICE_BEFORE
				},
				verb = Value::code(verb)
			),
			edits: vec![edit]
		}]
	}
}

/// Create a diagnostic for an incomplete drop or keep clause. The fix inserts
/// the commonest direction of the verb as a placeholder after it: `lowest`
/// after `drop`, and `highest` after `keep`.
///
/// # Parameters
/// - `keep`: Whether the verb is `keep` rather than `drop`.
/// - `verb_end`: The byte offset of the end of the verb.
///
/// # Returns
/// A diagnostic with an `IncompleteDropClause` or `IncompleteKeepClause`
/// kind and a suggestion with a placeholder for the direction.
fn make_incomplete_clause(keep: bool, verb_end: usize) -> Diagnostic
{
	let (kind, verb, direction) = if keep
	{
		(DiagnosticKind::IncompleteKeepClause, "keep", "highest")
	}
	else
	{
		(DiagnosticKind::IncompleteDropClause, "drop", "lowest")
	};
	Diagnostic {
		kind,
		span: SourceSpan {
			start: verb_end.saturating_sub(verb.len()),
			end: verb_end
		},
		message: text!(
			catalog::EXPECTED_DIRECTION_AFTER,
			lowest = Value::code("lowest"),
			highest = Value::code("highest"),
			verb = Value::code(verb)
		),
		related: vec![],
		suggestions: vec![Suggestion {
			description: if keep
			{
				text!(catalog::FIX_INSERT_KEEP_DIRECTION)
			}
			else
			{
				text!(catalog::FIX_INSERT_DROP_DIRECTION)
			},
			edits: vec![Edit {
				span: SourceSpan {
					start: verb_end,
					end: verb_end
				},
				replacement: format!(" {direction}"),
				placeholders: vec![Placeholder {
					span: SourceSpan {
						start: 1,
						end: 1 + direction.len()
					},
					description: text!(catalog::PHRASE_DIRECTION),
					valid_kinds: DIRECTION_KINDS
				}]
			}]
		}]
	}
}

/// Pad a token that a fix inserts at a position of the source, with a space
/// before it unless whitespace, or the start of the source, precedes the
/// position, or the token is a range operator, and with a space after it unless
/// whitespace, a closing delimiter, a separator, or the end of the source
/// follows the position, so that the token runs into neither neighbor, e.g., `=
/// 1 2 times` rather than `= 12 times` for `= 1` before `2 times`.
///
/// # Parameters
/// - `source`: The source.
/// - `pos`: The byte offset of the position.
/// - `token`: The token.
///
/// # Returns
/// The padded token, and the byte offset of the token within it.
fn padded(source: &str, pos: usize, token: &str) -> (String, usize)
{
	let before = &source[..pos];
	let after = &source[pos..];
	let mut text = String::new();
	// A range operator binds to the start of its range, e.g., `1..=`.
	if !before.is_empty()
		&& !before.ends_with(is_token_space)
		&& !token.starts_with("..")
	{
		text.push(' ');
	}
	let start = text.len();
	text.push_str(token);
	if !after.is_empty()
		&& !after.starts_with(is_token_space)
		&& !after.starts_with([')', ']', '}', ',', ':'])
	{
		text.push(' ');
	}
	(text, start)
}

/// Create an edit that inserts a padded token at a position of the source,
/// and marks the token as a placeholder, if it is one.
///
/// # Parameters
/// - `source`: The source.
/// - `pos`: The byte offset of the position.
/// - `token`: The token.
/// - `placeholder`: The description and the valid kinds of the placeholder that
///   the token is, if any.
///
/// # Returns
/// The edit.
fn padded_insertion(
	source: &str,
	pos: usize,
	token: &str,
	placeholder: Option<(Text, &'static [Text])>
) -> Edit
{
	let (replacement, start) = padded(source, pos, token);
	Edit {
		span: SourceSpan {
			start: pos,
			end: pos
		},
		placeholders: placeholder
			.map(|(description, valid_kinds)| Placeholder {
				span: SourceSpan {
					start,
					end: start + token.len()
				},
				description,
				valid_kinds
			})
			.into_iter()
			.collect(),
		replacement
	}
}

/// Answer the span of the token at a position of the source, or an empty span
/// there, at the end of the source.
///
/// # Parameters
/// - `source`: The source.
/// - `pos`: The byte offset of the position.
/// - `at_eof`: Whether the position is at the end of the source, but for
///   whitespace.
///
/// # Returns
/// The span.
fn token_span(source: &str, pos: usize, at_eof: bool) -> SourceSpan
{
	if at_eof
	{
		return SourceSpan {
			start: pos,
			end: pos
		};
	}
	let (start, end, _) = unexpected_token(source, pos);
	SourceSpan { start, end }
}

/// Create a diagnostic for a `reroll` or `explode` that no predicate follows.
/// The fix inserts the commonest predicate of the verb as a placeholder: `= 1`
/// for a reroll, and `=` and the highest face of the dice for an explode.
///
/// # Parameters
/// - `source`: The source.
/// - `kind`: The kind of the clause.
/// - `threshold`: The threshold of the predicate, as the [repair](Repair::Fix)
///   supplies it.
/// - `verb_end`: The byte offset of the end of the verb.
/// - `pos`: The byte offset where the predicate was expected.
///
/// # Returns
/// A diagnostic with a `MissingRerollPredicate` or `MissingExplodePredicate`
/// kind and a suggestion with a placeholder for the predicate.
fn make_missing_predicate(
	source: &str,
	kind: PredicatedKind,
	threshold: i32,
	verb_end: usize,
	pos: usize
) -> Diagnostic
{
	let verb = kind.keyword();
	let predicate = format!("= {threshold}");
	Diagnostic {
		kind: ClausePart::Predicate.missing(kind),
		span: SourceSpan {
			start: verb_end.saturating_sub(verb.len()),
			end: verb_end
		},
		message: text!(
			catalog::EXPECTED_PREDICATE_AFTER,
			in_keyword = Value::code("in"),
			verb = Value::code(verb)
		),
		related: vec![],
		suggestions: vec![Suggestion {
			description: match kind
			{
				PredicatedKind::Reroll =>
				{
					text!(catalog::FIX_INSERT_REROLL_PREDICATE)
				},
				PredicatedKind::Explode =>
				{
					text!(catalog::FIX_INSERT_EXPLODE_PREDICATE)
				}
			},
			edits: vec![padded_insertion(
				source,
				pos,
				&predicate,
				Some((text!(catalog::PHRASE_PREDICATE), PREDICATE_KINDS))
			)]
		}]
	}
}

/// Create a diagnostic for an operand of the predicate of a reroll or explode
/// clause that is missing after the token that precedes it: the threshold
/// after a comparator, the start of a range after `in`, or the end of a range
/// after its operator. The fix inserts the placeholder operand, `0`.
///
/// # Parameters
/// - `source`: The source.
/// - `kind`: The kind of the clause.
/// - `part`: The missing operand: [`ClausePart::Threshold`],
///   [`ClausePart::RangeStart`], or [`ClausePart::RangeEnd`].
/// - `before`: The span of the token before the operand, or `None` if a fix
///   supplied it, as it may the range operator.
/// - `at`: The span of the token where the operand was expected, which the
///   diagnostic spans if `before` is `None`.
/// - `pos`: The byte offset where the operand was expected.
/// - `signed`: Whether a `-` begins the operand, as its sign, from which the
///   fix must not separate the placeholder, lest it read as a subtraction.
///
/// # Returns
/// A diagnostic of the [kind](ClausePart::missing) of the part, and a
/// suggestion with a placeholder for the operand.
fn make_missing_operand(
	source: &str,
	kind: PredicatedKind,
	part: ClausePart,
	before: Option<SourceSpan>,
	at: SourceSpan,
	pos: usize,
	signed: bool
) -> Diagnostic
{
	let after = before.map(|before| {
		Value::code(source[before.start..before.end].to_string())
	});
	let (expected, expected_after, what): (
		&'static Message,
		&'static Message,
		&'static Message
	) = match part
	{
		ClausePart::Threshold => (
			&catalog::EXPECTED_THRESHOLD,
			&catalog::EXPECTED_THRESHOLD_AFTER,
			&catalog::PHRASE_THRESHOLD
		),
		ClausePart::RangeStart => (
			&catalog::EXPECTED_LIST_OR_RANGE,
			&catalog::EXPECTED_LIST_OR_RANGE_AFTER,
			&catalog::PHRASE_RANGE_START
		),
		_ => (
			&catalog::EXPECTED_RANGE_END,
			&catalog::EXPECTED_RANGE_END_AFTER,
			&catalog::PHRASE_RANGE_END
		)
	};
	let message = match after
	{
		Some(after) =>
		{
			Text::new(expected_after, vec![Arg::new("after", after)])
		},
		None => Text::fixed(expected)
	};
	let description =
		text!(catalog::FIX_INSERT, what = Value::phrase(Text::fixed(what)));
	let operand = PLACEHOLDER_OPERAND.to_string();
	let mut edit = padded_insertion(
		source,
		pos,
		&operand,
		Some((Text::fixed(what), THRESHOLD_KINDS))
	);
	if signed && edit.replacement.starts_with(' ')
	{
		edit.replacement.remove(0);
		for placeholder in &mut edit.placeholders
		{
			placeholder.span.start -= 1;
			placeholder.span.end -= 1;
		}
	}
	Diagnostic {
		kind: part.missing(kind),
		span: before.unwrap_or(at),
		message,
		related: vec![],
		suggestions: vec![Suggestion {
			description,
			edits: vec![edit]
		}]
	}
}

/// Create a diagnostic for a range of a reroll or explode clause whose start
/// no range operator follows. The fix inserts the inclusive operator, `..=`,
/// as a placeholder, since the author of two endpoints most likely means to
/// include both.
///
/// # Parameters
/// - `source`: The source.
/// - `kind`: The kind of the clause.
/// - `pos`: The byte offset where the operator was expected.
/// - `at_eof`: Whether the position is at the end of the source.
///
/// # Returns
/// A diagnostic with a `MissingRerollRangeOperator` or
/// `MissingExplodeRangeOperator` kind and a suggestion with a placeholder for
/// the operator.
fn make_missing_range_operator(
	source: &str,
	kind: PredicatedKind,
	pos: usize,
	at_eof: bool
) -> Diagnostic
{
	Diagnostic {
		kind: ClausePart::RangeOperator.missing(kind),
		span: token_span(source, pos, at_eof),
		message: text!(
			catalog::EXPECTED_RANGE_OPERATOR,
			half_open = Value::code(".."),
			inclusive = Value::code("..=")
		),
		related: vec![],
		suggestions: vec![Suggestion {
			description: text!(
				catalog::FIX_INSERT,
				what = Value::phrase(text!(catalog::PHRASE_RANGE_OPERATOR))
			),
			edits: vec![padded_insertion(
				source,
				pos,
				"..=",
				Some((
					text!(catalog::PHRASE_RANGE_OPERATOR),
					RANGE_OPERATOR_KINDS
				))
			)]
		}]
	}
}

/// Create a diagnostic for a limit of a reroll or explode clause that no
/// `time` or `times` follows. The fix inserts `time` after the count `1`, and
/// `times` otherwise, as [`Display`] writes them.
///
/// # Parameters
/// - `source`: The source.
/// - `kind`: The kind of the clause.
/// - `before_end`: The byte offset of the end of the count, `∞`, or
///   `unlimited`.
/// - `pos`: The byte offset where the `time` or `times` was expected.
/// - `at_eof`: Whether the position is at the end of the source.
/// - `singular`: Whether the count is the constant `1`.
///
/// # Returns
/// A diagnostic with a `MissingRerollTimes` or `MissingExplodeTimes` kind and
/// a suggestion.
fn make_missing_times(
	source: &str,
	kind: PredicatedKind,
	before_end: usize,
	pos: usize,
	at_eof: bool,
	singular: bool
) -> Diagnostic
{
	let word = if singular { "time" } else { "times" };
	let before = &source[..before_end];
	let after = ["∞", "unlimited"]
		.into_iter()
		.find(|keyword| before.ends_with(keyword));
	Diagnostic {
		kind: ClausePart::Times.missing(kind),
		span: token_span(source, pos, at_eof),
		message: match after
		{
			Some(keyword) => text!(
				catalog::EXPECTED_TIMES_AFTER,
				word = Value::code(word),
				after = Value::code(keyword)
			),
			None => text!(
				catalog::EXPECTED_TIMES_AFTER_COUNT,
				word = Value::code(word)
			)
		},
		related: vec![],
		suggestions: vec![Suggestion {
			description: text!(
				catalog::FIX_INSERT_TOKEN,
				token = Value::code(word)
			),
			edits: vec![padded_insertion(source, pos, word, None)]
		}]
	}
}

/// Create a diagnostic for a call of a function that the language spells
/// otherwise, `max` or `min`. The fix replaces the name with the keyword of
/// the call, `highest` or `lowest`.
///
/// # Parameters
/// - `name`: The name, as written.
/// - `direction`: The direction of the call that the language spells it as.
/// - `pos`: The byte offset of the name.
///
/// # Returns
/// A diagnostic with an `UnknownFunction` kind and a suggestion that replaces
/// the name.
fn make_unknown_function(
	name: &str,
	direction: Direction,
	pos: usize
) -> Diagnostic
{
	let keyword = direction.keyword();
	Diagnostic {
		kind: DiagnosticKind::UnknownFunction {
			name: name.to_string()
		},
		span: SourceSpan {
			start: pos,
			end: pos + name.len()
		},
		message: text!(
			catalog::UNKNOWN_FUNCTION,
			name = Value::code(name.to_string()),
			keyword = Value::code(keyword)
		),
		related: vec![],
		suggestions: vec![Suggestion {
			description: text!(
				catalog::FIX_REPLACE,
				old = Value::code(name.to_string()),
				new = Value::code(keyword)
			),
			edits: vec![replacement(pos, pos + name.len(), keyword)]
		}]
	}
}

/// Create a diagnostic for a call of one argument. For a dice argument, the
/// first fix keeps the highest or lowest die, as the author most likely
/// meant, since the argument is a value, not a pool of dice, e.g., `4D6 keep
/// highest` for `highest(4D6)`. Otherwise, the first fix replaces the call
/// with its argument, grouped unless it may stand bare, e.g., `(1 + 2)` for
/// `highest(1 + 2)`; for a dice argument, this is the second fix. The last fix
/// inserts a second argument.
///
/// # Parameters
/// - `source`: The source.
/// - `lone`: The call.
/// - `opener`: The byte offset of the `(` of the call.
/// - `close`: The byte offset of the `)` of the call.
///
/// # Returns
/// A diagnostic with a `LoneArgument` kind and its suggestions.
fn make_lone_argument(
	source: &str,
	lone: LoneArgument,
	opener: usize,
	close: usize
) -> Diagnostic
{
	let keyword = lone.direction.keyword();
	let name_end = lone.call
		+ source[lone.call..opener]
			.trim_end_matches(is_token_space)
			.len();
	let argument = lone.argument;
	let replace = |head: &str, tail: &str| {
		vec![
			replacement(lone.call, argument.start, head),
			replacement(argument.end, close + 1, tail),
		]
	};
	let mut suggestions = Vec::new();
	if lone.dice
	{
		suggestions.push(Suggestion {
			description: match lone.direction
			{
				Direction::Highest => text!(catalog::FIX_KEEP_HIGHEST_DIE),
				Direction::Lowest => text!(catalog::FIX_KEEP_LOWEST_DIE)
			},
			edits: replace("", &format!(" keep {keyword}"))
		});
	}
	suggestions.push(
		if lone.bare
		{
			Suggestion {
				description: text!(catalog::FIX_ARGUMENT_ALONE),
				edits: replace("", "")
			}
		}
		else
		{
			Suggestion {
				description: text!(catalog::FIX_ARGUMENT_ALONE_GROUPED),
				edits: replace("(", ")")
			}
		}
	);
	suggestions.push(Suggestion {
		description: text!(catalog::FIX_INSERT_SECOND_ARGUMENT),
		edits: vec![Edit {
			span: SourceSpan {
				start: argument.end,
				end: argument.end
			},
			replacement: ", 0".into(),
			placeholders: vec![Placeholder {
				span: SourceSpan { start: 2, end: 3 },
				description: text!(catalog::PHRASE_ARGUMENT),
				valid_kinds: OPERAND_KINDS
			}]
		}]
	});
	Diagnostic {
		kind: DiagnosticKind::LoneArgument,
		span: SourceSpan {
			start: lone.call,
			end: name_end
		},
		message: text!(catalog::LONE_ARGUMENT, keyword = Value::code(keyword)),
		related: vec![],
		suggestions
	}
}

/// Create a diagnostic for two arguments of a call that lack the `,` between
/// them. The fix inserts the `,` just after the first argument.
///
/// # Parameters
/// - `source`: The source.
/// - `after`: The byte offset of the end of the first argument.
/// - `pos`: The byte offset of the second argument.
///
/// # Returns
/// A diagnostic with a `MissingComma` kind and a suggestion that inserts the
/// `,`.
fn make_missing_comma(source: &str, after: usize, pos: usize) -> Diagnostic
{
	// The second argument begins with a token that may begin an operand, so
	// show just that token, e.g., `2` rather than `2)`.
	let token =
		token(Span::new(&source[pos..])).map_or("", |token| *token.fragment());
	let comma = if after == pos { ", " } else { "," };
	Diagnostic {
		kind: DiagnosticKind::MissingComma,
		span: SourceSpan {
			start: pos,
			end: pos + token.len()
		},
		message: text!(
			catalog::EXPECTED_COMMA_BEFORE,
			comma = Value::code(","),
			token = Value::code(token.to_string())
		),
		related: vec![],
		suggestions: vec![Suggestion {
			description: text!(
				catalog::FIX_INSERT_TOKEN,
				token = Value::code(",")
			),
			edits: vec![insertion(after, comma)]
		}]
	}
}

/// Create a diagnostic for a `,` after the last argument of a call, or after
/// the last value of a list: custom faces, or the list of a reroll or explode
/// clause. The fix removes the `,`, and the whitespace after it.
///
/// # Parameters
/// - `comma`: The byte offset of the `,`.
/// - `close`: The byte offset of the `)` or `]` after it.
/// - `item`: What the `,` should precede, `argument` or `value`.
///
/// # Returns
/// A diagnostic with a `TrailingComma` kind and a suggestion that removes the
/// `,`.
fn make_trailing_comma(comma: usize, close: usize, item: &str) -> Diagnostic
{
	Diagnostic {
		kind: DiagnosticKind::TrailingComma,
		span: SourceSpan {
			start: comma,
			end: comma + 1
		},
		message: if item == "argument"
		{
			text!(catalog::EXPECTED_ANOTHER_ARGUMENT, comma = Value::code(","))
		}
		else
		{
			text!(catalog::EXPECTED_ANOTHER_VALUE, comma = Value::code(","))
		},
		related: vec![],
		suggestions: vec![Suggestion {
			description: text!(
				catalog::FIX_REMOVE_TOKEN,
				token = Value::code(",")
			),
			edits: vec![replacement(comma, close, "")]
		}]
	}
}

/// Create a diagnostic for a call that stands ungrouped where only an atom
/// may. The fix encloses the call in parentheses; this supplies only the `(`,
/// to which the doctor adds the `)` once the parser has read the call.
///
/// # Parameters
/// - `source`: The source.
/// - `pos`: The byte offset of the call.
/// - `operand`: The operand that the call stands as.
///
/// # Returns
/// A diagnostic with an `UngroupedCall` kind and a suggestion that inserts the
/// `(`.
fn make_ungrouped_call(source: &str, pos: usize, operand: Operand)
-> Diagnostic
{
	// The name, as written, which a fix may have replaced, e.g., `max`.
	let name = &source[pos..];
	let name = &name[..name
		.find(|c: char| c == '(' || is_token_space(c))
		.unwrap_or(name.len())];
	use PredicatedKind::{Explode, Reroll};
	let what: &'static Message = match operand
	{
		Operand::DiceCount => &catalog::PHRASE_DICE_COUNT,
		Operand::Faces => &catalog::PHRASE_FACES_OF_DICE,
		Operand::DropCount => &catalog::PHRASE_DROP_COUNT,
		Operand::KeepCount => &catalog::PHRASE_KEEP_COUNT,
		Operand::Threshold(Reroll) => &catalog::PHRASE_REROLL_THRESHOLD,
		Operand::Threshold(Explode) => &catalog::PHRASE_EXPLODE_THRESHOLD,
		Operand::RangeStart(Reroll) => &catalog::PHRASE_REROLL_RANGE_START,
		Operand::RangeStart(Explode) => &catalog::PHRASE_EXPLODE_RANGE_START,
		Operand::RangeEnd(Reroll) => &catalog::PHRASE_REROLL_RANGE_END,
		Operand::RangeEnd(Explode) => &catalog::PHRASE_EXPLODE_RANGE_END,
		Operand::Limit(Reroll) => &catalog::PHRASE_REROLL_LIMIT_COUNT,
		Operand::Limit(Explode) => &catalog::PHRASE_EXPLODE_LIMIT_COUNT
	};
	Diagnostic {
		kind: DiagnosticKind::UngroupedCall,
		span: SourceSpan {
			start: pos,
			end: pos + name.len()
		},
		message: text!(
			catalog::UNGROUPED_CALL,
			name = Value::code(name.to_string()),
			what = Value::phrase(Text::fixed(what))
		),
		related: vec![],
		suggestions: vec![Suggestion {
			description: text!(catalog::FIX_GROUP_CALL),
			edits: vec![insertion(pos, "(")]
		}]
	}
}

/// Create a diagnostic for a bare closing delimiter with no matching opener.
/// The fix removes the spurious closer. Emitted from
/// [`analyze`](Doctor::analyze) when an expression was expected at the error
/// position but the source has `)`, `]`, or `}` there instead.
///
/// # Parameters
/// - `closer`: The unmatched closing delimiter character.
/// - `pos`: The byte offset of the closer.
///
/// # Returns
/// A diagnostic with an
/// [`UnopenedDelimiter`](DiagnosticKind::UnopenedDelimiter) kind and a single
/// suggestion that removes the offending character.
fn make_unopened_delimiter(closer: char, pos: usize) -> Diagnostic
{
	Diagnostic {
		kind: DiagnosticKind::UnopenedDelimiter { closer },
		span: SourceSpan {
			start: pos,
			end: pos + closer.len_utf8()
		},
		message: text!(
			catalog::UNOPENED_CLOSER,
			closer = Value::code(closer.to_string())
		),
		related: vec![],
		suggestions: vec![Suggestion {
			description: text!(
				catalog::FIX_REMOVE_UNOPENED,
				closer = Value::code(closer.to_string())
			),
			edits: vec![replacement(pos, pos + closer.len_utf8(), "")]
		}]
	}
}

/// Create a diagnostic for braced text that begins with `#`, which no name
/// may, e.g., `{#x}` or `{ # x}`. Braced text that begins with `#` is reserved
/// for notation other than names, so there is no fix.
///
/// # Parameters
/// - `source`: The source.
/// - `opener`: The byte offset of the `{`.
///
/// # Returns
/// A diagnostic with a `ReservedName` kind, which spans the braced text,
/// through its `}`, or else through the end of the text before the next `{`
/// or the end of the source, if the text begins with `#`; `None` otherwise.
fn make_reserved_name(source: &str, opener: usize) -> Option<Diagnostic>
{
	let after = &source[opener + 1..];
	if !after
		.trim_start_matches(char::is_whitespace)
		.starts_with('#')
	{
		return None;
	}
	let end = match after.find(['{', '}'])
	{
		Some(at) if after[at..].starts_with('}') => at + 1,
		Some(at) => after[..at].trim_end_matches(is_token_space).len(),
		None => after.trim_end_matches(is_token_space).len()
	};
	Some(Diagnostic {
		kind: DiagnosticKind::ReservedName,
		span: SourceSpan {
			start: opener,
			end: opener + 1 + end
		},
		message: text!(catalog::RESERVED_NAME, hash = Value::code("#")),
		related: vec![],
		suggestions: vec![]
	})
}

/// Create a diagnostic for a character of [stray whitespace](stray_whitespace).
/// The fix replaces it with a space.
///
/// # Parameters
/// - `source`: The original source.
/// - `start`: The byte offset of the character.
/// - `end`: The byte offset of the end of the character.
///
/// # Returns
/// A diagnostic with an `UnexpectedToken` kind that shows the character by its
/// code point, e.g., `U+00A0`, since it would be invisible.
fn make_stray_whitespace(source: &str, start: usize, end: usize) -> Diagnostic
{
	let (_, _, token) = unexpected_token(source, start);
	Diagnostic {
		kind: DiagnosticKind::UnexpectedToken,
		span: SourceSpan { start, end },
		message: text!(
			catalog::STRAY_WHITESPACE,
			token = Value::code(token.to_string())
		),
		related: vec![],
		suggestions: vec![Suggestion {
			description: text!(
				catalog::FIX_REPLACE_WITH_SPACE,
				token = Value::code(token.to_string())
			),
			edits: vec![replacement(start, end, " ")]
		}]
	}
}

/// Create a diagnostic for an empty or whitespace-only expression. The fix
/// inserts `0` as a placeholder.
///
/// # Parameters
/// - `start`: The byte offset of the whitespace that the expression supplants.
/// - `end`: The byte offset of the end of the whitespace, i.e., of the source.
///
/// # Returns
/// A diagnostic with an `EmptyExpression` kind and a suggestion with a
/// placeholder for the expression.
fn make_empty_expression(start: usize, end: usize) -> Diagnostic
{
	Diagnostic {
		kind: DiagnosticKind::EmptyExpression,
		span: SourceSpan { start: 0, end: 0 },
		message: text!(catalog::EXPECTED_EXPRESSION),
		related: vec![],
		suggestions: vec![Suggestion {
			description: text!(
				catalog::FIX_INSERT,
				what = Value::phrase(text!(catalog::PHRASE_EXPRESSION))
			),
			edits: vec![Edit {
				span: SourceSpan { start, end },
				replacement: "0".into(),
				placeholders: vec![Placeholder {
					span: SourceSpan { start: 0, end: 1 },
					description: text!(catalog::PHRASE_EXPRESSION),
					valid_kinds: OPERAND_KINDS
				}]
			}]
		}]
	}
}

////////////////////////////////////////////////////////////////////////////////
//                          Semantic error analysis.                          //
////////////////////////////////////////////////////////////////////////////////

/// Run the [validator](Validator) over a parsed [function](Function) and
/// translate any [semantic error](CompilationError) into a [`Diagnostic`].
///
/// Invoked from [`diagnose`] only after the original source parses cleanly —
/// that is, when no fixes have been applied — so that semantic
/// diagnostics reference the user's actual source text rather than a
/// fix-synthesized variant. Returns an empty vector when the validator
/// accepts the function, or a single-element vector when it rejects it.
///
/// # Type parameters
/// - `'src`: The lifetime of the source text from which `ast` was parsed.
///
/// # Parameters
/// - `ast`: The parsed function to validate.
///
/// # Returns
/// The semantic diagnostics produced by the validator, in source order.
pub(crate) fn run_validator<'src>(ast: &Function<'src>) -> Vec<Diagnostic>
{
	match Validator::validate(ast)
	{
		Ok(()) => Vec::new(),
		Err(error) => vec![analyze_semantic_error(ast, error)]
	}
}

/// Translate a [semantic error](CompilationError) into a [`Diagnostic`].
///
/// Exhaustively matches the variants [`Validator::validate`] is permitted to
/// produce today. The `ParseError` and `OptimizationFailed` arms are statically
/// unreachable — the parser has already succeeded by the time this helper runs,
/// and the optimizer is not invoked from the diagnostic pipeline — but listing
/// them explicitly (rather than using a wildcard) forces a compile-time
/// consideration whenever a new [`CompilationError`] variant is introduced.
///
/// # Type parameters
/// - `'src`: The lifetime of the source text from which `ast` was parsed.
///
/// # Parameters
/// - `ast`: The parsed function that produced the error.
/// - `error`: The semantic error returned by [`Validator::validate`].
///
/// # Returns
/// A [`Diagnostic`] describing the semantic error, with a rename suggestion
/// whose corrected source parses and validates cleanly.
fn analyze_semantic_error<'src>(
	ast: &Function<'src>,
	error: CompilationError<'src>
) -> Diagnostic
{
	match error
	{
		CompilationError::DuplicateParameter {
			name,
			first,
			duplicate
		} => make_duplicate_parameter(ast, &name, first, duplicate),
		CompilationError::BindingCollidesWithParameter {
			name,
			parameter,
			binding
		} =>
		{
			make_binding_collides_with_parameter(ast, &name, parameter, binding)
		},
		CompilationError::DuplicateBinding {
			name,
			first,
			duplicate
		} => make_duplicate_binding(ast, &name, first, duplicate),
		CompilationError::UseBeforeBind {
			name,
			reference,
			binding
		} => make_use_before_bind(ast, &name, reference, binding),
		CompilationError::ParseError(_)
		| CompilationError::OptimizationFailed =>
		{
			unreachable!(
				"Validator::validate produces only semantic errors; \
				 ParseError is produced by the parser and OptimizationFailed \
				 by the optimizer, neither of which is reached from \
				 diagnose() at this point"
			)
		}
	}
}

/// Build a
/// [`BindingCollidesWithParameter`](DiagnosticKind::BindingCollidesWithParameter)
/// diagnostic with a rename [`Suggestion`] whose fresh name collides with no
/// name in the function, so that the suggestion resolves this error without
/// introducing another, though a source with several errors needs the fixes of
/// all of them.
///
/// The primary [`span`](Diagnostic::span) points at the binding-site name; a
/// single [`RelatedLabel`] points at the colliding parameter declaration. The
/// suggestion splices a fresh name into the binding span — references in the
/// body are deliberately left alone because there is no safe way to pick which
/// of them (if any) was intended to refer to the parameter rather than the
/// binding.
///
/// # Type parameters
/// - `'src`: The lifetime of the source text from which `ast` was parsed.
///
/// # Parameters
/// - `ast`: The parsed function (used to enumerate in-use names).
/// - `name`: The colliding name.
/// - `parameter`: The span of the colliding parameter declaration.
/// - `binding`: The span of the binding-site name.
///
/// # Returns
/// A fully-formed [`Diagnostic`] with one rename [`Suggestion`].
fn make_binding_collides_with_parameter<'src>(
	ast: &Function<'src>,
	name: &str,
	parameter: SourceSpan,
	binding: SourceSpan
) -> Diagnostic
{
	let used = collect_in_use_names(ast);
	let fresh = suggest_rename_with_pool(name, &used);
	Diagnostic {
		kind: DiagnosticKind::BindingCollidesWithParameter {
			name: name.to_string()
		},
		span: binding,
		message: text!(
			catalog::BINDING_SHADOWS_PARAMETER,
			name = Value::code(name.to_string())
		),
		related: vec![RelatedLabel {
			span: parameter,
			message: text!(catalog::LABEL_DECLARED_AS_PARAMETER)
		}],
		suggestions: vec![Suggestion {
			description: text!(
				catalog::FIX_RENAME_BINDING,
				name = Value::code(fresh.clone())
			),
			edits: vec![replacement(binding.start, binding.end, &fresh)]
		}]
	}
}

/// Build a [`DuplicateBinding`](DiagnosticKind::DuplicateBinding) diagnostic
/// with a rename [`Suggestion`] whose fresh name collides with no name in the
/// function, so that the suggestion resolves this error without introducing
/// another, though a source with several errors needs the fixes of all of
/// them.
///
/// The primary [`span`](Diagnostic::span) points at the duplicate binding-site
/// name; a single [`RelatedLabel`] points at the first binding. The suggestion
/// splices a fresh name into the duplicate binding span — references in the
/// body are deliberately left alone because there is no safe way to pick which
/// one (if any) was intended to refer to the rebinding rather than the
/// original.
///
/// # Type parameters
/// - `'src`: The lifetime of the source text from which `ast` was parsed.
///
/// # Parameters
/// - `ast`: The parsed function (used to enumerate in-use names).
/// - `name`: The rebound name.
/// - `first`: The span of the first binding-site name.
/// - `duplicate`: The span of the duplicate binding-site name.
///
/// # Returns
/// A fully-formed [`Diagnostic`] with one rename [`Suggestion`].
fn make_duplicate_binding<'src>(
	ast: &Function<'src>,
	name: &str,
	first: SourceSpan,
	duplicate: SourceSpan
) -> Diagnostic
{
	let used = collect_in_use_names(ast);
	let fresh = suggest_rename_with_pool(name, &used);
	Diagnostic {
		kind: DiagnosticKind::DuplicateBinding {
			name: name.to_string()
		},
		span: duplicate,
		message: text!(
			catalog::BINDING_BOUND_TWICE,
			name = Value::code(name.to_string())
		),
		related: vec![RelatedLabel {
			span: first,
			message: text!(catalog::LABEL_FIRST_BOUND)
		}],
		suggestions: vec![Suggestion {
			description: text!(
				catalog::FIX_RENAME_DUPLICATE_BINDING,
				name = Value::code(fresh.clone())
			),
			edits: vec![replacement(duplicate.start, duplicate.end, &fresh)]
		}]
	}
}

/// Build a [`UseBeforeBind`](DiagnosticKind::UseBeforeBind) diagnostic with a
/// rename [`Suggestion`] whose fresh name collides with no name in the
/// function, so that the suggestion resolves this error without introducing
/// another, though a source with several errors needs the fixes of all of
/// them.
///
/// The primary [`span`](Diagnostic::span) points at the offending reference; a
/// single [`RelatedLabel`] points at the later binding site. The suggestion
/// splices a fresh name into the binding site — the forward reference is then
/// reinterpreted as an external variable. Renaming the binding rather than the
/// reference is consistent with [`make_binding_collides_with_parameter`] and
/// [`make_duplicate_binding`]: always rewrite the declaration, never the
/// references.
///
/// # Type parameters
/// - `'src`: The lifetime of the source text from which `ast` was parsed.
///
/// # Parameters
/// - `ast`: The parsed function (used to enumerate in-use names).
/// - `name`: The name referenced before its binding.
/// - `reference`: The span of the offending reference.
/// - `binding`: The span of the binding-site name that appears later in the
///   source.
///
/// # Returns
/// A fully-formed [`Diagnostic`] with one rename [`Suggestion`].
fn make_use_before_bind<'src>(
	ast: &Function<'src>,
	name: &str,
	reference: SourceSpan,
	binding: SourceSpan
) -> Diagnostic
{
	let used = collect_in_use_names(ast);
	let fresh = suggest_rename_with_pool(name, &used);
	Diagnostic {
		kind: DiagnosticKind::UseBeforeBind {
			name: name.to_string()
		},
		span: reference,
		message: text!(
			catalog::REFERENCE_PRECEDES_BINDING,
			name = Value::code(name.to_string())
		),
		related: vec![RelatedLabel {
			span: binding,
			message: text!(catalog::LABEL_BOUND)
		}],
		suggestions: vec![Suggestion {
			description: text!(
				catalog::FIX_RENAME_BINDING,
				name = Value::code(fresh.clone())
			),
			edits: vec![replacement(binding.start, binding.end, &fresh)]
		}]
	}
}

/// Collect every name that is in use anywhere in `ast`: formal parameters,
/// [local-binding](crate::ast::Binding) names, and
/// [variable references](crate::ast::Variable). A fresh name suggested against
/// this pool is guaranteed to collide with nothing currently in the function.
///
/// # Type parameters
/// - `'a`: The lifetime of the borrow of the function.
///
/// # Parameters
/// - `ast`: The parsed function.
///
/// # Returns
/// A set containing every parameter, binding, and variable-reference name.
pub(crate) fn collect_in_use_names<'a>(
	ast: &'a Function<'_>
) -> HashSet<&'a str>
{
	let mut names: HashSet<&'a str> = HashSet::new();
	if let Some(ref parameters) = ast.parameters
	{
		for param in parameters
		{
			names.insert(&param.name);
		}
	}
	for event in Walk::new(Node::Expression(&ast.body))
	{
		match event
		{
			Event::Enter(Node::Expression(Expression::Variable(v))) =>
			{
				names.insert(&v.name);
			},
			Event::Enter(Node::Expression(Expression::Binding(b))) =>
			{
				names.insert(&b.name);
			},
			_ =>
			{}
		}
	}
	names
}

/// Build a [`DuplicateParameter`](DiagnosticKind::DuplicateParameter)
/// diagnostic with a rename suggestion whose fresh name collides with no name
/// in the function, so that the suggestion resolves this error without
/// introducing another, though a source with several errors needs the fixes of
/// all of them.
///
/// The primary [`span`](Diagnostic::span) points at the duplicate
/// occurrence; a single [`RelatedLabel`] on [`related`](Diagnostic::related)
/// points at the first occurrence. The suggestion splices a fresh name
/// produced by [`suggest_rename_with_pool`] into the duplicate span —
/// references in the body are deliberately left alone because there is no safe
/// way to pick which one of them (if any) was intended to refer to a different
/// binding. The fresh name avoids every name in use, not just the parameters,
/// so that it neither collides with a local binding, as `{y}` would in
/// `{x}, {x}: {y}@(1)`, nor captures a reference to an external variable.
///
/// # Type parameters
/// - `'src`: The lifetime of the source text from which `ast` was parsed.
///
/// # Parameters
/// - `ast`: The parsed function (used to enumerate the names in use).
/// - `name`: The duplicated parameter name.
/// - `first`: The span of the first occurrence of `name`.
/// - `duplicate`: The span of the duplicate occurrence that triggered the
///   error.
///
/// # Returns
/// A fully-formed [`Diagnostic`] with one rename [`Suggestion`].
fn make_duplicate_parameter<'src>(
	ast: &Function<'src>,
	name: &str,
	first: SourceSpan,
	duplicate: SourceSpan
) -> Diagnostic
{
	let used = collect_in_use_names(ast);
	let fresh = suggest_rename_with_pool(name, &used);
	Diagnostic {
		kind: DiagnosticKind::DuplicateParameter {
			name: name.to_string()
		},
		span: duplicate,
		message: text!(
			catalog::PARAMETER_DECLARED_TWICE,
			name = Value::code(name.to_string())
		),
		related: vec![RelatedLabel {
			span: first,
			message: text!(catalog::LABEL_FIRST_DECLARED)
		}],
		suggestions: vec![Suggestion {
			description: text!(
				catalog::FIX_RENAME_DUPLICATE_PARAMETER,
				name = Value::code(fresh.clone())
			),
			edits: vec![replacement(duplicate.start, duplicate.end, &fresh)]
		}]
	}
}

/// Suggest a fresh name that does not collide with any name in `used`, for
/// the rename suggestions of duplicate parameters and of
/// [local-binding](crate::ast::Binding) errors alike.
///
/// When the name is a single ASCII letter — the common case, given dice
/// expressions tend to use terse names like `x`, `y`, `a`, `b` — the
/// replacement is the first unused letter encountered by **bumping from the
/// highest attested same-case single-letter name** and wrapping through the
/// alphabet. So `{x}, {x}` becomes `{x}, {y}` (bump `x` → `y`),
/// `{a}, {b}, {b}, {c}` becomes `{a}, {b}, {d}, {c}` (bump highest `c` → `d`),
/// `{a}, {x}, {x}` becomes `{a}, {x}, {y}` (bump highest `x` → `y`), and
/// `{a}, {z}, {z}` becomes `{a}, {z}, {b}` (bump `z` wraps past `a`, which is
/// taken, and lands on `b`). Continuing from the user's apparent "trajectory"
/// is usually more natural than filling the earliest alphabetic gap, which
/// would produce `{a}, {x}, {b}` in the third example.
///
/// When the name has more than one character, or all 26 letters in the
/// matching case are already in use, the replacement falls through to a `newN`
/// form (`new0`, `new1`, …), where `N` is the first non-negative integer for
/// which the resulting name is unused. The `newN` loop likewise skips over
/// names the user has already adopted, so `{abc}, {new0}, {abc}` becomes
/// `{abc}, {new0}, {new1}`.
///
/// # Parameters
/// - `duplicate`: The name to rename.
/// - `used`: The set of names already in use, against which the candidate must
///   not collide.
///
/// # Returns
/// A fresh name that does not appear in `used`.
fn suggest_rename_with_pool(duplicate: &str, used: &HashSet<&str>) -> String
{
	let mut chars = duplicate.chars();
	if let (Some(c), None) = (chars.next(), chars.next())
		&& c.is_ascii_alphabetic()
	{
		let start = if c.is_ascii_uppercase() { b'A' } else { b'a' };
		// The highest attested same-case single-letter name. The duplicate
		// itself is always attested, so `highest` is at least `c`.
		let highest = used
			.iter()
			.filter_map(|n| {
				let mut cs = n.chars();
				match (cs.next(), cs.next())
				{
					(Some(ch), None)
						if ch.is_ascii_alphabetic()
							&& ch.is_ascii_uppercase()
								== c.is_ascii_uppercase() =>
					{
						Some(ch as u8)
					},
					_ => None
				}
			})
			.max()
			.unwrap_or(c as u8);
		// Iterate the 25 other letters by bumping forward from `highest` and
		// wrapping through the alphabet. `offset == 26` would loop back to
		// `highest`, which is attested, so 1..26 is sufficient.
		for offset in 1u8..26
		{
			let code = start + ((highest - start + offset) % 26);
			let candidate = (code as char).to_string();
			if !used.contains(candidate.as_str())
			{
				return candidate;
			}
		}
	}
	for i in 0usize..
	{
		let candidate = format!("new{}", i);
		if !used.contains(candidate.as_str())
		{
			return candidate;
		}
	}
	unreachable!("cannot exhaust usize worth of `newN` candidates")
}

////////////////////////////////////////////////////////////////////////////////
//                                The doctor.                                 //
////////////////////////////////////////////////////////////////////////////////

/// Diagnose a source string, collecting all parse errors, semantic errors, and
/// suggested fixes.
///
/// The doctor runs two alternative passes. If the source parses cleanly, the
/// doctor runs the semantic [`Validator`] against the AST and translates any
/// error into a corresponding [`Diagnostic`]. Otherwise, it parses the source
/// once more, in the parser's recovery mode: wherever the parse cannot
/// continue, the parser consults the doctor, which diagnoses the failure and,
/// if it can, answers a repair that corresponds to the first suggestion of the
/// diagnostic, so that the parse continues as though the source had been
/// edited. This continues until the parse succeeds (all errors collected) or
/// an unfixable error is encountered. The semantic pass is skipped after any
/// fix, because attaching semantic diagnostics to fix-synthesized characters
/// the user never typed would mislead them about what their source actually
/// says.
///
/// ```mermaid
/// sequenceDiagram
///     participant D as diagnose
///     participant P as Parser
///     participant R as Doctor
///     participant V as Validator
///     D->>P: parse(source)
///     alt parses cleanly
///         P-->>D: AST
///         D->>V: validate(AST)
///         V-->>D: semantic error, if any
///     else fails
///         P-->>D: error
///         Note over D,R: blank the stray whitespace of the source to spaces
///         D->>P: parse_recovering(text, doctor)
///         loop each failure
///             P->>R: repair(failure)
///             R->>R: diagnose, record the fix
///             R-->>P: repair, or stop if unfixable
///         end
///         P-->>D: recovered AST, or error
///         D->>R: finish(recovered)
///         R-->>D: diagnostics, corrected source
///     end
/// ```
///
/// # Parameters
/// - `source`: The source string to diagnose.
///
/// # Returns
/// A [`DiagnoseResult`] containing all diagnostics and, if all parse errors
/// were fixable, the corrected source string. Semantic diagnostics never
/// prevent the corrected-source return: a duplicate-parameter program
/// produces a diagnostic *and* a `corrected_source` equal to the original
/// input, because the source already parses.
///
/// # Performance
/// Designed for keystroke-speed execution. The doctor parses the source at most
/// three times, whatever the number of errors, and takes time linear in the
/// length of the source: the clean parse, the recovering parse, and, for
/// formal parameters without a `:`, a parse of the completed definition. The
/// semantic pass runs at most once per call.
///
/// # Examples
/// Single error with an unambiguous fix:
///
/// ```rust
/// use xdy::diagnostics::{DiagnosticKind, diagnose};
///
/// let result = diagnose("{x");
/// assert_eq!(result.diagnostics.len(), 1);
/// assert!(matches!(
///     result.diagnostics[0].kind,
///     DiagnosticKind::UnclosedDelimiter { opener: '{', .. }
/// ));
/// assert_eq!(
///     result.corrected_source.as_deref(),
///     Some("{x}")
/// );
/// ```
///
/// An error collected by the recovering parse:
///
/// ```rust
/// use xdy::diagnostics::{DiagnosticKind, diagnose};
///
/// let result = diagnose("3D6 + + 1D3");
/// assert_eq!(result.diagnostics.len(), 1);
/// assert!(matches!(
///     result.diagnostics[0].kind,
///     DiagnosticKind::MissingRightOperand { operator: '+' }
/// ));
/// // The corrected source inserts `0` as a placeholder operand.
/// assert!(result.corrected_source.is_some());
/// // The corrected source parses cleanly.
/// assert!(
///     xdy::Parser::parse(
///         result.corrected_source.as_ref().unwrap()
///     ).is_ok()
/// );
/// ```
///
/// A semantic diagnostic on a program that otherwise parses cleanly:
///
/// ```rust
/// use xdy::diagnostics::{DiagnosticKind, diagnose};
///
/// let result = diagnose("{x}, {x}: {x}");
/// assert_eq!(result.diagnostics.len(), 1);
/// assert!(matches!(
///     result.diagnostics[0].kind,
///     DiagnosticKind::DuplicateParameter { .. }
/// ));
/// // Semantic diagnostics don't prevent `corrected_source`; the original
/// // source already parses, so it is returned verbatim.
/// assert_eq!(result.corrected_source.as_deref(), Some("{x}, {x}: {x}"));
/// ```
#[cfg_attr(doc, aquamarine::aquamarine)]
pub fn diagnose(source: &str) -> DiagnoseResult
{
	// Fast path: if the source parses cleanly, skip the recovering parse and
	// run the semantic pass directly on the AST. Fixing up a syntactically
	// invalid source first and then reporting a semantic error against the
	// fix-synthesized text would attach diagnostics to characters the user
	// never typed, which is confusing — so semantic checks run only on the
	// unmodified original.
	if let Ok(ast) = Parser::parse(source)
	{
		return DiagnoseResult {
			diagnostics: run_validator(&ast),
			corrected_source: Some(source.to_string())
		};
	}

	// The parser reads the stray whitespace as spaces, and the doctor
	// diagnoses it instead.
	let (text, strays) = blank_strays(source);
	let mut doctor = Doctor::new(&text, source, strays);
	let recovered =
		Parser::parse_recovering(&text, &mut doctor, &mut Silent).is_ok();
	doctor.finish(recovered)
}

/// Parse a source in recovery mode, as [`diagnose`] does, with the doctor as
/// the policy, so that the parse repairs every failure that the doctor can
/// fix, and report every token that the parse reads to a sink. The parser
/// reads the [stray whitespace](stray_whitespace) of the source as spaces of
/// the same length, so every span is a span of the source.
///
/// # Type parameters
/// - `S`: The type of the sink.
///
/// # Parameters
/// - `source`: The source.
/// - `sink`: The sink of the tokens that the parse reads.
pub(crate) fn recover<S: TokenSink>(source: &str, sink: &mut S)
{
	let (text, strays) = blank_strays(source);
	let mut doctor = Doctor::new(&text, source, strays);
	// The tokens are the product; the diagnosis and the outcome are not.
	let _ = Parser::parse_recovering(&text, &mut doctor, sink);
}

/// Replace the [stray whitespace](stray_whitespace) of a source with spaces of
/// the same length, so that the parser reads it as whitespace between tokens.
///
/// # Parameters
/// - `source`: The source.
///
/// # Returns
/// The source with its stray whitespace replaced, and the byte offsets of the
/// start and end of each character of stray whitespace, in order.
fn blank_strays(source: &str) -> (String, Vec<(usize, usize)>)
{
	let strays = stray_whitespace(source);
	let mut text = source.as_bytes().to_vec();
	for &(start, end) in &strays
	{
		text[start..end].fill(b' ');
	}
	let text = String::from_utf8(text)
		.expect("replacing whole characters with spaces preserves UTF-8");
	(text, strays)
}
