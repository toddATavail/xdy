//! # Parse errors
//!
//! Herein is error handling support for the parser, including types and
//! utilities that facilitate the creation of user-friendly error messages.

use std::{
	error::Error,
	fmt::{self, Display, Formatter}
};

use nom::error::{ErrorKind, ParseError as _};

use crate::{
	parser::token,
	text::{Localizable, Text, Value, catalog, text}
};

use super::Span;

////////////////////////////////////////////////////////////////////////////////
//                               Parse errors.                                //
////////////////////////////////////////////////////////////////////////////////

/// A parse error, compatible with `nom`'s requirements. The error type is
/// designed as an improvement over
/// [VerboseError](nom_language::error::VerboseError), at least because it
/// preserves the rightmost _parse error_ of an [`alt`](nom::branch::alt)
/// combinator rather than the one produced by the rightmost _alternative_.
///
/// # Type parameters
/// - `'src`: The lifetime of the source text being parsed. Error spans
///   reference slices of the original input.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct ParseError<'src>
{
	/// The errors accumulated during parsing, in reverse order, i.e., the last
	/// error is the outermost error. The first error lies at the rightmost
	/// position that the parse reached, and so do the _leading_ errors that
	/// immediately follow it. Only the leading errors determine the
	/// [expectations](NomErrorKind::expectations) and the
	/// [rendering](Display) of the parse error, so the list keeps at most one
	/// error beyond them, and its length does not grow with the depth of the
	/// input.
	pub errors: Vec<(Span<'src>, NomErrorKind<'src>)>
}

impl<'src> ParseError<'src>
{
	/// Record an outer error, unless the list already records an error away
	/// from the rightmost position. Every outer error lies at or before the
	/// errors that it encloses, so once an error lies before the rightmost
	/// position, no later error is leading. The list keeps the first error that
	/// is not leading, which marks the end of the leading errors for the
	/// engine's recovery mode.
	///
	/// # Parameters
	/// - `input`: The input at which the error applies.
	/// - `kind`: The kind of error.
	fn push(&mut self, input: Span<'src>, kind: NomErrorKind<'src>)
	{
		match (self.errors.first(), self.errors.last())
		{
			(Some((first, _)), Some((last, _)))
				if last.location_offset() != first.location_offset() =>
			{},
			_ => self.errors.push((input, kind))
		}
	}
}

/// The error kind for [`ParseError`].
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum NomErrorKind<'src>
{
	/// The label provided by the [`context`](nom::error::context) combinator,
	/// which is used to understand the context of the failed parse. Each label
	/// is a single classifier, e.g., "constant", "variable", "identifier",
	/// etc., that denotes an expectation of the parser at the corresponding
	/// parse position.
	Context(&'static str),

	/// A synthetic error, produced by the [`alt`](nom::branch::alt) combinator
	/// when merging errors at equivalent parse positions. Each element of the
	/// vector represents an aborted parse that failed at the same parse
	/// position.
	Synthetic(Vec<ParseError<'src>>),

	/// The character expected by the [`char`](nom::character::complete::char)
	/// combinator.
	Char(char),

	/// The `nom` [error kind](ErrorKind), which indicates which of the
	/// standard combinators produced the error.
	Nom(ErrorKind)
}

impl NomErrorKind<'_>
{
	/// Compute the parse expectations for the receiver.
	///
	/// # Returns
	/// The requested parse expectations, in no particular order, perhaps with
	/// repetitions.
	pub fn expectations(&self) -> Vec<Expectation>
	{
		let mut expectations = Vec::new();
		match self
		{
			NomErrorKind::Context(c) =>
			{
				expectations.extend_from_slice(expected_for_classifier(c));
			},
			NomErrorKind::Synthetic(merged) =>
			{
				// For each error that occurs at the rightmost parse position,
				// we recurse.
				let rightmost = &merged[0].errors[0].0;
				merged.iter().for_each(|error| {
					error
						.errors
						.iter()
						.take_while(|(span, _)| {
							span.location_offset()
								== rightmost.location_offset()
						})
						.for_each(|(_, kind)| {
							expectations.append(&mut kind.expectations())
						});
				})
			},
			NomErrorKind::Char(c) =>
			{
				expectations.push(Expectation::Char(*c));
			},
			NomErrorKind::Nom(e) => match e
			{
				ErrorKind::Eof => expectations.push(Expectation::EndOfInput),
				_ =>
				{
					// Ignore other `nom` errors, as we handle most others
					// through context only.
				}
			}
		}
		expectations
	}
}

/// What the parser expected at the position where it failed.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum Expectation
{
	/// A literal token, such as `(`, `highest(`, or `times`.
	Token(&'static str),

	/// A literal character, such as `)`.
	Char(char),

	/// An integer, as a constant, a dice count, or a face count.
	Integer,

	/// A digit, after the sign of an integer.
	Digit,

	/// A dice expression, such as `3D6`.
	DiceExpression,

	/// The definition of a formal parameter, such as `{x}:`.
	ParameterDefinition,

	/// A local binding, such as `{x}@(3D6)`.
	Binding,

	/// The name between braces.
	Identifier,

	/// The end of the input.
	EndOfInput
}

impl Expectation
{
	/// Answer whether the receiver is the literal token `token`.
	///
	/// # Parameters
	/// - `token`: The token.
	///
	/// # Returns
	/// `true` if the receiver is a [`Token`](Self::Token) or a
	/// [`Char`](Self::Char) that spells `token`.
	pub fn is_token(&self, token: &str) -> bool
	{
		match self
		{
			Self::Token(t) => *t == token,
			Self::Char(c) => token.chars().eq(std::iter::once(*c)),
			_ => false
		}
	}
}

impl Localizable for Expectation
{
	fn text(&self) -> Text
	{
		match self
		{
			Self::Token(token) =>
			{
				text!(catalog::QUOTED_CODE, code = Value::code(*token))
			},
			Self::Char(c) =>
			{
				text!(catalog::QUOTED_CODE, code = Value::code(c.to_string()))
			},
			Self::Integer => text!(catalog::INTEGER),
			Self::Digit => text!(catalog::DIGIT),
			Self::DiceExpression => text!(catalog::DICE_EXPRESSION),
			Self::ParameterDefinition => text!(catalog::PARAMETER_DEFINITION),
			Self::Binding => text!(catalog::BINDING),
			Self::Identifier => text!(catalog::IDENTIFIER),
			Self::EndOfInput => text!(catalog::END_OF_INPUT)
		}
	}
}

impl Display for Expectation
{
	fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result
	{
		write!(f, "{}", self.text())
	}
}

impl Error for ParseError<'_> {}

impl<'src> nom::error::ParseError<Span<'src>> for ParseError<'src>
{
	fn from_error_kind(input: Span<'src>, kind: ErrorKind) -> Self
	{
		Self {
			errors: vec![(input, NomErrorKind::Nom(kind))]
		}
	}

	fn append(input: Span<'src>, kind: ErrorKind, mut other: Self) -> Self
	{
		other.push(input, NomErrorKind::Nom(kind));
		other
	}

	fn from_char(input: Span<'src>, c: char) -> Self
	{
		Self {
			errors: vec![(input, NomErrorKind::Char(c))]
		}
	}

	fn or(self, other: Self) -> Self
	{
		assert!(!self.errors.is_empty());
		assert!(!other.errors.is_empty());

		// The alternatives were supplied by the `alt` combinator, and we only
		// want to keep the errors associated with rightmost parses. We compare
		// the first error of each alternative, as it represents the rightmost
		// parse position.
		match (&self.errors[0], &other.errors[0])
		{
			((span, _), (other_span, _))
				if span.location_offset() > other_span.location_offset() =>
			{
				self
			},
			((span, _), (other_span, _))
				if span.location_offset() < other_span.location_offset() =>
			{
				other
			},
			((input, _), _) => Self {
				errors: vec![(
					*input,
					NomErrorKind::Synthetic(vec![self, other])
				)]
			}
		}
	}
}

impl<'src> nom::error::ContextError<Span<'src>> for ParseError<'src>
{
	fn add_context(
		input: Span<'src>,
		ctx: &'static str,
		mut other: Self
	) -> Self
	{
		other.push(input, NomErrorKind::Context(ctx));
		other
	}
}

impl<'src, E> nom::error::FromExternalError<Span<'src>, E> for ParseError<'src>
{
	fn from_external_error(input: Span<'src>, kind: ErrorKind, _e: E) -> Self
	{
		Self::from_error_kind(input, kind)
	}
}

impl Localizable for ParseError<'_>
{
	fn text(&self) -> Text
	{
		assert!(!self.errors.is_empty());

		let rightmost = self.errors[0].0;
		let expectations = self
			.errors
			.iter()
			.take_while(|(span, _)| {
				span.location_offset() == rightmost.location_offset()
			})
			.flat_map(|(_, kind)| kind.expectations())
			.collect::<Vec<_>>();
		let found =
			token(rightmost).map_or(text!(catalog::END_OF_INPUT), |t| {
				text!(
					catalog::QUOTED_CODE,
					code = Value::code(t.fragment().to_string())
				)
			});
		// Every error should carry an expectation at its rightmost position,
		// but rendering must never panic, so an error that carries none merely
		// reports what it found.
		let detail = match expected(&expectations)
		{
			Some(expected) => text!(
				catalog::EXPECTED_BUT_FOUND,
				expected = Value::phrase(expected),
				found = Value::phrase(found)
			),
			None => text!(catalog::UNEXPECTED, found = Value::phrase(found))
		};
		text!(
			catalog::PARSE_ERROR,
			line = Value::number(rightmost.location_line()),
			column = Value::number(rightmost.get_column()),
			offset = Value::number(rightmost.location_offset()),
			detail = Value::phrase(detail)
		)
	}
}

impl Display for ParseError<'_>
{
	fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result
	{
		assert!(!self.errors.is_empty());

		writeln!(f, "{}", self.text())?;
		let rightmost = self.errors[0].0;
		let column = rightmost.get_column();
		// Output the full line containing the error.
		let line = String::from_utf8_lossy(rightmost.get_line_beginning());
		writeln!(f, "  {}", line)?;
		// Output the visual locator for the error.
		write!(f, "  {}^", " ".repeat(column - 1))
	}
}

////////////////////////////////////////////////////////////////////////////////
//                     Communicating parser expectations.                     //
////////////////////////////////////////////////////////////////////////////////

/// Answer the aggregated lexical expectations for the given parse position
/// classifiers, in the order of their English renderings, without repetition,
/// as one phrase of alternatives: `integer`, ``integer or `(` ``, or
/// ``integer, `(`, or `{` ``.
///
/// # Parameters
/// - `expectations`: The expectations.
///
/// # Returns
/// A phrase suitable for presentation to the user, or `None` if there are no
/// expectations.
fn expected(expectations: &[Expectation]) -> Option<Text>
{
	let mut texts = expectations
		.iter()
		.map(|expectation| {
			let text = expectation.text();
			(text.to_string(), text)
		})
		.collect::<Vec<_>>();
	texts.sort_by(|(a, _), (b, _)| a.cmp(b));
	texts.dedup_by(|(a, _), (b, _)| a == b);
	let mut texts = texts.into_iter().map(|(_, text)| text);
	let first = texts.next()?;
	let Some(second) = texts.next()
	else
	{
		return Some(first)
	};
	let rest = texts.collect::<Vec<_>>();
	let Some((last, middle)) = rest.split_last()
	else
	{
		return Some(text!(
			catalog::ALTERNATIVES_TWO,
			first = Value::phrase(first),
			second = Value::phrase(second)
		))
	};
	let init = middle.iter().cloned().fold(
		text!(
			catalog::ALTERNATIVES_JOIN,
			init = Value::phrase(first),
			next = Value::phrase(second)
		),
		|init, next| {
			text!(
				catalog::ALTERNATIVES_JOIN,
				init = Value::phrase(init),
				next = Value::phrase(next)
			)
		}
	);
	Some(text!(
		catalog::ALTERNATIVES_MANY,
		init = Value::phrase(init),
		last = Value::phrase(last.clone())
	))
}

/// The lexical expectations wherever an expression may begin.
const EXPRESSION_EXPECTATIONS: &[Expectation] = &[
	Expectation::Token("{"),
	Expectation::Token("["),
	Expectation::Token("("),
	Expectation::Token("-"),
	Expectation::Token("highest("),
	Expectation::Token("lowest("),
	Expectation::DiceExpression,
	Expectation::Integer
];

/// Answer the lexical expectations for a given parse position classifier.
///
/// # Parameters
/// - `classifier`: The parse position classifier.
///
/// # Returns
/// The expectations at any parse position labeled by the given classifier.
fn expected_for_classifier(classifier: &str) -> &'static [Expectation]
{
	match classifier
	{
		FUNCTION_CONTEXT => &[
			Expectation::ParameterDefinition,
			Expectation::Token("{"),
			Expectation::Token("["),
			Expectation::Token("("),
			Expectation::Token("-"),
			Expectation::Token("highest("),
			Expectation::Token("lowest("),
			Expectation::DiceExpression,
			Expectation::Integer
		],
		PARAMETER_CONTEXT => &[Expectation::ParameterDefinition],
		NEXT_PARAMETER_CONTEXT => &[Expectation::Token(",")],
		FUNCTION_BODY_CONTEXT => EXPRESSION_EXPECTATIONS,
		EXPRESSION_CONTEXT => EXPRESSION_EXPECTATIONS,
		RANGE_CONTEXT => &[Expectation::Token("[")],
		RANGE_START_CONTEXT => EXPRESSION_EXPECTATIONS,
		RANGE_END_CONTEXT => EXPRESSION_EXPECTATIONS,
		DICE_CONTEXT => &[
			Expectation::Token("{"),
			Expectation::Token("("),
			Expectation::Integer
		],
		STANDARD_DICE_CONTEXT => &[
			Expectation::Token("{"),
			Expectation::Token("("),
			Expectation::Integer
		],
		CUSTOM_DICE_CONTEXT => &[
			Expectation::Token("{"),
			Expectation::Token("("),
			Expectation::Integer
		],
		DICE_COUNT_CONTEXT => &[
			Expectation::Token("{"),
			Expectation::Token("("),
			Expectation::Integer
		],
		STANDARD_FACES_CONTEXT => &[
			Expectation::Token("{"),
			Expectation::Token("("),
			Expectation::Integer
		],
		CUSTOM_FACES_CONTEXT => &[Expectation::Token("[")],
		DROP_EXPRESSION_CONTEXT => &[
			Expectation::Token("{"),
			Expectation::Token("("),
			Expectation::Integer
		],
		KEEP_EXPRESSION_CONTEXT => &[
			Expectation::Token("{"),
			Expectation::Token("("),
			Expectation::Integer
		],
		GROUP_CONTEXT => &[Expectation::Token("(")],
		VARIABLE_CONTEXT => &[Expectation::Token("{")],
		BINDING_CONTEXT => &[Expectation::Binding],
		BINDING_EXPRESSION_CONTEXT => EXPRESSION_EXPECTATIONS,
		IDENTIFIER_CONTEXT => &[Expectation::Identifier],
		CONSTANT_CONTEXT => &[Expectation::Integer],
		DIGITS_CONTEXT => &[Expectation::Digit],
		CLOSING_PAREN_CONTEXT => &[Expectation::Token(")")],
		CLOSING_BRACKET_CONTEXT => &[Expectation::Token("]")],
		CLOSING_BRACE_CONTEXT => &[Expectation::Token("}")],
		RIGHT_OPERAND_CONTEXT => EXPRESSION_EXPECTATIONS,
		DROP_DIRECTION_CONTEXT =>
		{
			&[Expectation::Token("lowest"), Expectation::Token("highest")]
		},
		KEEP_DIRECTION_CONTEXT =>
		{
			&[Expectation::Token("lowest"), Expectation::Token("highest")]
		},
		REROLL_PREDICATE_CONTEXT | EXPLODE_PREDICATE_CONTEXT => &[
			Expectation::Token("="),
			Expectation::Token("!="),
			Expectation::Token("≠"),
			Expectation::Token("<"),
			Expectation::Token("<="),
			Expectation::Token("≤"),
			Expectation::Token(">"),
			Expectation::Token(">="),
			Expectation::Token("≥"),
			Expectation::Token("in")
		],
		REROLL_THRESHOLD_CONTEXT | EXPLODE_THRESHOLD_CONTEXT => &[
			Expectation::Token("{"),
			Expectation::Token("("),
			Expectation::Integer
		],
		REROLL_RANGE_START_CONTEXT | EXPLODE_RANGE_START_CONTEXT => &[
			Expectation::Token("["),
			Expectation::Token("{"),
			Expectation::Token("("),
			Expectation::Integer
		],
		REROLL_RANGE_OPERATOR_CONTEXT | EXPLODE_RANGE_OPERATOR_CONTEXT =>
		{
			&[Expectation::Token(".."), Expectation::Token("..=")]
		},
		REROLL_RANGE_END_CONTEXT | EXPLODE_RANGE_END_CONTEXT => &[
			Expectation::Token("{"),
			Expectation::Token("("),
			Expectation::Integer
		],
		REROLL_COUNT_CONTEXT | EXPLODE_COUNT_CONTEXT => &[
			Expectation::Token("{"),
			Expectation::Token("("),
			Expectation::Integer
		],
		REROLL_TIMES_CONTEXT | EXPLODE_TIMES_CONTEXT =>
		{
			&[Expectation::Token("time"), Expectation::Token("times")]
		},
		ARGUMENT_CONTEXT => EXPRESSION_EXPECTATIONS,
		unexpected =>
		{
			unreachable!("unexpected context classifier: {}", unexpected)
		}
	}
}

////////////////////////////////////////////////////////////////////////////////
//                            Context classifiers.                            //
////////////////////////////////////////////////////////////////////////////////

/// Context classifier for the `function` production rule.
pub(crate) const FUNCTION_CONTEXT: &str = "function";

/// Context classifier for the `parameter` production rule.
pub(crate) const PARAMETER_CONTEXT: &str = "parameter";

/// Context classifier for the next parameter in a function definition.
pub(crate) const NEXT_PARAMETER_CONTEXT: &str = "next parameter";

/// Context classifier for a function body.
pub(crate) const FUNCTION_BODY_CONTEXT: &str = "function body";

/// Context classifier for the `expression` production rule.
pub(crate) const EXPRESSION_CONTEXT: &str = "expression";

/// Context classifier for the `range` production rule.
pub(crate) const RANGE_CONTEXT: &str = "range";

/// Context classifier for the start of a range.
pub(crate) const RANGE_START_CONTEXT: &str = "range start";

/// Context classifier for the end of a range.
pub(crate) const RANGE_END_CONTEXT: &str = "range end";

/// Context classifier for the `dice` production rule.
pub(crate) const DICE_CONTEXT: &str = "dice";

/// Context classifier for the `standard_dice` production rule.
pub(crate) const STANDARD_DICE_CONTEXT: &str = "standard dice";

/// Context classifier for the `custom_dice` production rule.
pub(crate) const CUSTOM_DICE_CONTEXT: &str = "custom dice";

/// Context classifier for the `dice_count` production rule.
pub(crate) const DICE_COUNT_CONTEXT: &str = "dice count";

/// Context classifier for the `standard_faces` production rule.
pub(crate) const STANDARD_FACES_CONTEXT: &str = "standard faces";

/// Context classifier for the `custom_faces` production rule.
pub(crate) const CUSTOM_FACES_CONTEXT: &str = "custom faces";

/// Context classifier for the `drop_expression` production rule.
pub(crate) const DROP_EXPRESSION_CONTEXT: &str = "drop expression";

/// Context classifier for the `drop_expression` production rule as the count
/// of a keep clause.
pub(crate) const KEEP_EXPRESSION_CONTEXT: &str = "keep expression";

/// Context classifier for the `group` production rule.
pub(crate) const GROUP_CONTEXT: &str = "primary";

/// Context classifier for the `variable` production rule.
pub(crate) const VARIABLE_CONTEXT: &str = "variable";

/// Context classifier for the `binding` production rule.
pub(crate) const BINDING_CONTEXT: &str = "binding";

/// Context classifier for the bound expression of a `binding` production.
pub(crate) const BINDING_EXPRESSION_CONTEXT: &str = "binding expression";

/// Context classifier for the `IDENTIFIER` production rule.
pub(crate) const IDENTIFIER_CONTEXT: &str = "identifier";

/// Context classifier for the `CONSTANT` production rule.
pub(crate) const CONSTANT_CONTEXT: &str = "constant";

/// Context classifier for the digits after the sign of a signed integer.
pub(crate) const DIGITS_CONTEXT: &str = "digits";

/// Context classifier for a missing closing parenthesis.
pub(crate) const CLOSING_PAREN_CONTEXT: &str = "closing paren";

/// Context classifier for a missing closing bracket.
pub(crate) const CLOSING_BRACKET_CONTEXT: &str = "closing bracket";

/// Context classifier for a missing closing brace.
pub(crate) const CLOSING_BRACE_CONTEXT: &str = "closing brace";

/// Context classifier for a missing right operand of a binary operator.
pub(crate) const RIGHT_OPERAND_CONTEXT: &str = "right operand";

/// Context classifier for a missing drop direction (`lowest` or `highest`).
pub(crate) const DROP_DIRECTION_CONTEXT: &str = "drop direction";

/// Context classifier for a missing keep direction (`lowest` or `highest`).
pub(crate) const KEEP_DIRECTION_CONTEXT: &str = "keep direction";

/// Context classifier for a missing reroll predicate: a comparator, or `in`.
pub(crate) const REROLL_PREDICATE_CONTEXT: &str = "reroll predicate";

/// Context classifier for the threshold of a comparison of a reroll.
pub(crate) const REROLL_THRESHOLD_CONTEXT: &str = "reroll threshold";

/// Context classifier for what follows the `in` of a reroll: a list, or the
/// start of a range.
pub(crate) const REROLL_RANGE_START_CONTEXT: &str = "reroll range start";

/// Context classifier for a missing range operator (`..` or `..=`) of a
/// reroll.
pub(crate) const REROLL_RANGE_OPERATOR_CONTEXT: &str = "reroll range operator";

/// Context classifier for the end of a range of a reroll.
pub(crate) const REROLL_RANGE_END_CONTEXT: &str = "reroll range end";

/// Context classifier for the count of the limit of a reroll, a drop
/// expression.
pub(crate) const REROLL_COUNT_CONTEXT: &str = "reroll count";

/// Context classifier for a missing `time` or `times` after the count of a
/// reroll, or after `∞` or `unlimited`.
pub(crate) const REROLL_TIMES_CONTEXT: &str = "reroll times";

/// Context classifier for a missing explode predicate: a comparator, or `in`.
pub(crate) const EXPLODE_PREDICATE_CONTEXT: &str = "explode predicate";

/// Context classifier for the threshold of a comparison of an explode.
pub(crate) const EXPLODE_THRESHOLD_CONTEXT: &str = "explode threshold";

/// Context classifier for what follows the `in` of an explode: a list, or the
/// start of a range.
pub(crate) const EXPLODE_RANGE_START_CONTEXT: &str = "explode range start";

/// Context classifier for a missing range operator (`..` or `..=`) of an
/// explode.
pub(crate) const EXPLODE_RANGE_OPERATOR_CONTEXT: &str =
	"explode range operator";

/// Context classifier for the end of a range of an explode.
pub(crate) const EXPLODE_RANGE_END_CONTEXT: &str = "explode range end";

/// Context classifier for the count of the limit of an explode, a drop
/// expression.
pub(crate) const EXPLODE_COUNT_CONTEXT: &str = "explode count";

/// Context classifier for a missing `time` or `times` after the count of an
/// explode, or after `∞` or `unlimited`.
pub(crate) const EXPLODE_TIMES_CONTEXT: &str = "explode times";

/// The context classifiers of the parts of a reroll or explode clause, which
/// differ only in their verbs.
#[derive(Debug)]
pub(crate) struct PredicatedContexts
{
	/// The classifier for a missing predicate: a comparator, or `in`.
	pub(crate) predicate: &'static str,

	/// The classifier for the threshold of a comparison.
	pub(crate) threshold: &'static str,

	/// The classifier for what follows the `in`: a list, or the start of a
	/// range.
	pub(crate) range_start: &'static str,

	/// The classifier for a missing range operator, `..` or `..=`.
	pub(crate) range_operator: &'static str,

	/// The classifier for the end of a range.
	pub(crate) range_end: &'static str,

	/// The classifier for the count of the limit.
	pub(crate) count: &'static str,

	/// The classifier for a missing `time` or `times`.
	pub(crate) times: &'static str
}

/// The context classifiers of the parts of a reroll clause.
pub(crate) const REROLL_CONTEXTS: PredicatedContexts = PredicatedContexts {
	predicate: REROLL_PREDICATE_CONTEXT,
	threshold: REROLL_THRESHOLD_CONTEXT,
	range_start: REROLL_RANGE_START_CONTEXT,
	range_operator: REROLL_RANGE_OPERATOR_CONTEXT,
	range_end: REROLL_RANGE_END_CONTEXT,
	count: REROLL_COUNT_CONTEXT,
	times: REROLL_TIMES_CONTEXT
};

/// The context classifiers of the parts of an explode clause.
pub(crate) const EXPLODE_CONTEXTS: PredicatedContexts = PredicatedContexts {
	predicate: EXPLODE_PREDICATE_CONTEXT,
	threshold: EXPLODE_THRESHOLD_CONTEXT,
	range_start: EXPLODE_RANGE_START_CONTEXT,
	range_operator: EXPLODE_RANGE_OPERATOR_CONTEXT,
	range_end: EXPLODE_RANGE_END_CONTEXT,
	count: EXPLODE_COUNT_CONTEXT,
	times: EXPLODE_TIMES_CONTEXT
};

/// Context classifier for an argument of a call of `highest` or `lowest`.
pub(crate) const ARGUMENT_CONTEXT: &str = "argument";
