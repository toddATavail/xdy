//! # Text
//!
//! Every sentence that `xDy` may show a person — the message of an error, of a
//! diagnostic, of a related label, the description of a suggested fix or of a
//! placeholder — is held as data rather than as a rendered string: a [`Text`],
//! which names a [`Message`] of the [catalog] and binds the [arguments](Arg)
//! that its template interpolates. [`Display`] renders a text in English, the
//! canonical language, by substituting its arguments into its template, so a
//! caller that needs only English needs nothing else. A host that shows `xDy`'s
//! errors in other languages renders the same text against its own translations
//! instead, keyed on the message's stable [id](Message::id), and needs no
//! knowledge of what each error means.
//!
//! ## Templates
//!
//! A template is a sentence with placeholders, each written `«name: Kind»`,
//! where `name` names an argument of the text and `Kind` says what sort of
//! value it is:
//!
//! * `Code`: source text, such as a token, a name, or a delimiter, shown
//!   verbatim and never translated. Every brace that a message shows is source
//!   text, so a template holds no `{` or `}` of its own.
//! * `Phrase`: a nested [`Text`], such as the name of a construct or a list of
//!   alternatives, which a host renders first, in the same language, and then
//!   interpolates.
//! * `Number`: an integer, which a host passes to its translations as a number,
//!   so that they may select plural forms by it.
//!
//! So the message [`UNEXPECTED_TOKEN`](catalog::UNEXPECTED_TOKEN) has the
//! template ``unexpected `«token: Code»` ``, and the text of an unexpected `)`
//! binds `token` to the code `)`:
//!
//! ```rust
//! use xdy::text::{Arg, Text, Value, catalog};
//!
//! let text = Text::new(
//!     &catalog::UNEXPECTED_TOKEN,
//!     vec![Arg::new("token", Value::code(")"))]
//! );
//! assert_eq!(text.message.id, "xdy-unexpected-token");
//! assert_eq!(text.to_string(), "unexpected `)`");
//! ```
//!
//! ## Stability
//!
//! The ids of the catalog, and the names and kinds of the placeholders of each
//! template, are public API, held to semantic versioning, since a host's
//! translations are keyed on them. The English wording of a template may
//! improve in any release, but a change to what a message means, or to the
//! arguments that it binds, takes a new id.
//!
//! ## Localizing
//!
//! Every error type of the crate, and
//! [`DiagnosticKind`](crate::diagnostics::DiagnosticKind), implements
//! [`Localizable`], which answers its [`Text`], and renders that text in
//! English as its [`Display`]. The
//! [messages](crate::diagnostics::Diagnostic::message),
//! [labels](crate::diagnostics::RelatedLabel::message), and
//! [descriptions](crate::diagnostics::Suggestion::description) of the
//! [doctor](crate::diagnostics::diagnose) are texts too. To render them in
//! another language, a host translates each message of the
//! [`CATALOG`] once, then renders a text by looking up its
//! message's id, rendering each [phrase](Value::Phrase) argument the same way,
//! and interpolating the arguments by name. [`fluent_source`] writes the
//! catalog as a [Fluent](https://projectfluent.org) resource, a starting point
//! for a host that keeps its translations in Fluent:
//!
//! ```rust
//! let source = xdy::text::fluent_source();
//! assert!(
//!     source.contains("xdy-unexpected-token = unexpected `{ $token }`\n")
//! );
//! ```

use std::{
	borrow::Cow,
	fmt::{self, Display, Formatter}
};

pub mod catalog;

use catalog::CATALOG;

////////////////////////////////////////////////////////////////////////////////
//                                 Messages.                                  //
////////////////////////////////////////////////////////////////////////////////

/// A message of the [catalog]: a stable id and the English template that it
/// renders.
///
/// # Examples
/// ```rust
/// use xdy::text::{Kind, catalog};
///
/// let message = &catalog::UNEXPECTED_TOKEN;
/// assert_eq!(message.id, "xdy-unexpected-token");
/// assert_eq!(message.template, "unexpected `«token: Code»`");
/// assert_eq!(
///     message.placeholders().collect::<Vec<_>>(),
///     [("token", Kind::Code)]
/// );
/// ```
#[derive(Debug, PartialEq, Eq, Hash)]
pub struct Message
{
	/// The stable identifier of the message, which a host keys its
	/// translations on. Every id begins with `xdy-`, and consists of ASCII
	/// lowercase letters, digits, and `-`, so that it is a valid Fluent
	/// identifier.
	pub id: &'static str,

	/// The canonical English template, whose placeholders are written
	/// `«name: Kind»`.
	pub template: &'static str
}

impl Message
{
	/// Answer the placeholders of the [template](Self::template), in the order
	/// written. A name that the template interpolates more than once is
	/// answered each time.
	///
	/// # Returns
	/// Each placeholder's name and [kind](Kind). A placeholder whose kind is
	/// not one of the three is answered as a [`Kind::Code`]; the catalog holds
	/// none such, which its tests ensure.
	pub fn placeholders(&self) -> impl Iterator<Item = (&'static str, Kind)>
	{
		segments(self.template).filter_map(|segment| match segment
		{
			Segment::Literal(_) => None,
			Segment::Placeholder { name, kind } => Some((name, kind))
		})
	}
}

/// The kind of value that a placeholder of a [template](Message::template)
/// interpolates, as its `«name: Kind»` spells it.
#[derive(Debug, Copy, Clone, PartialEq, Eq, Hash)]
pub enum Kind
{
	/// Source text, shown verbatim and never translated: a [`Value::Code`].
	Code,

	/// A nested text, rendered in the same language first: a
	/// [`Value::Phrase`].
	Phrase,

	/// An integer, by which a translation may select plural forms: a
	/// [`Value::Number`].
	Number
}

impl Kind
{
	/// Answer the kind that a placeholder spells.
	///
	/// # Parameters
	/// - `spelling`: The kind as a placeholder writes it, e.g., `Code`.
	///
	/// # Returns
	/// The kind, or `None` if the spelling names none.
	pub fn from_spelling(spelling: &str) -> Option<Self>
	{
		match spelling
		{
			"Code" => Some(Self::Code),
			"Phrase" => Some(Self::Phrase),
			"Number" => Some(Self::Number),
			_ => None
		}
	}
}

////////////////////////////////////////////////////////////////////////////////
//                                 Arguments.                                 //
////////////////////////////////////////////////////////////////////////////////

/// A sentence held as data: a [message](Message) of the [catalog] and the
/// [arguments](Arg) that its template interpolates. See the [module
/// documentation](self).
///
/// # Examples
/// A text renders in English as its [`Display`]:
///
/// ```rust
/// use xdy::text::{Arg, Text, Value, catalog};
///
/// let text = Text::new(
///     &catalog::BAD_ARITY,
///     vec![
///         Arg::new("expected", Value::number(2)),
///         Arg::new("given", Value::number(1))
///     ]
/// );
/// assert_eq!(text.to_string(), "expected 2 arguments but received 1");
/// ```
///
/// A text whose message binds nothing may be constant:
///
/// ```rust
/// use xdy::text::{Text, catalog};
///
/// const TEXT: Text = Text::fixed(&catalog::OPTIMIZATION_FAILED);
/// assert_eq!(TEXT.to_string(), "optimization failed");
/// ```
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct Text
{
	/// The message that the text renders.
	pub message: &'static Message,

	/// The arguments that the message's template interpolates, one per
	/// placeholder name, in any order.
	pub args: Cow<'static, [Arg]>
}

impl Text
{
	/// Construct a text of a message that binds no arguments.
	///
	/// # Parameters
	/// - `message`: The message, whose template has no placeholders.
	///
	/// # Returns
	/// The text.
	pub const fn fixed(message: &'static Message) -> Self
	{
		Self {
			message,
			args: Cow::Borrowed(&[])
		}
	}

	/// Construct a text of a message, binding its arguments.
	///
	/// # Parameters
	/// - `message`: The message.
	/// - `args`: One argument per placeholder name of the message's template,
	///   whose [value](Arg::value) is of the kind that the placeholder spells.
	///
	/// # Returns
	/// The text.
	///
	/// # Panics
	/// In a debug build, if the arguments do not bind exactly the names of the
	/// template's placeholders, each with a value of its kind. A release build
	/// renders a placeholder that no argument binds as written.
	pub fn new(message: &'static Message, args: Vec<Arg>) -> Self
	{
		debug_assert!(
			binds_exactly(message, &args),
			"the arguments of `{}` do not match its template: {:?}",
			message.id,
			args
		);
		Self {
			message,
			args: Cow::Owned(args)
		}
	}

	/// Answer the argument that binds a name, if any.
	///
	/// # Parameters
	/// - `name`: The name of a placeholder of the template.
	///
	/// # Returns
	/// The value of the argument, or `None` if no argument binds the name.
	pub fn arg(&self, name: &str) -> Option<&Value>
	{
		self.args
			.iter()
			.find(|arg| arg.name == name)
			.map(|arg| &arg.value)
	}
}

/// Answer whether `args` binds exactly the placeholders of the template of
/// `message`, each with a value of its kind.
///
/// # Parameters
/// - `message`: The message.
/// - `args`: The arguments.
///
/// # Returns
/// `true` if every placeholder has an argument of its kind, every argument has
/// a placeholder, and no name is bound twice.
fn binds_exactly(message: &Message, args: &[Arg]) -> bool
{
	let placeholders = message.placeholders().collect::<Vec<_>>();
	let bound = |name: &str, kind: Kind| {
		args.iter()
			.filter(|arg| arg.name == name)
			.map(|arg| arg.value.kind() == kind)
			.collect::<Vec<_>>()
			== [true]
	};
	placeholders.iter().all(|&(name, kind)| bound(name, kind))
		&& args
			.iter()
			.all(|arg| placeholders.iter().any(|&(name, _)| name == arg.name))
}

/// An argument of a [`Text`]: a placeholder name and the value bound to it.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct Arg
{
	/// The name of the placeholder that the argument binds.
	pub name: &'static str,

	/// The value bound to the placeholder.
	pub value: Value
}

impl Arg
{
	/// Construct an argument.
	///
	/// # Parameters
	/// - `name`: The name of the placeholder that the argument binds.
	/// - `value`: The value bound to the placeholder.
	///
	/// # Returns
	/// The argument.
	pub const fn new(name: &'static str, value: Value) -> Self
	{
		Self { name, value }
	}
}

/// The value of an [argument](Arg), of one of the three [kinds](Kind) that a
/// placeholder may spell.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum Value
{
	/// Source text, shown verbatim and never translated.
	///
	/// # Examples
	/// The token of ``unexpected `)` ``, the name of ``duplicate parameter
	/// `x` ``, or the braces of ``wrapped in `{}` ``.
	Code(Cow<'static, str>),

	/// A nested text, rendered in the same language before it is
	/// interpolated.
	///
	/// # Examples
	/// The `range start` of `expected range start before ...`, or the
	/// alternatives of ``expected constant or `(`, but found ...``.
	Phrase(Box<Text>),

	/// An integer, by which a translation may select plural forms.
	///
	/// # Examples
	/// The counts of `expected 2 arguments but received 1`.
	Number(i64)
}

impl Value
{
	/// Construct a value of source text.
	///
	/// # Parameters
	/// - `code`: The source text.
	///
	/// # Returns
	/// The value.
	pub fn code(code: impl Into<Cow<'static, str>>) -> Self
	{
		Self::Code(code.into())
	}

	/// Construct a value of a nested text.
	///
	/// # Parameters
	/// - `text`: The nested text.
	///
	/// # Returns
	/// The value.
	pub fn phrase(text: Text) -> Self { Self::Phrase(Box::new(text)) }

	/// Construct a value of an integer. An integer greater than the greatest
	/// `i64` saturates to it; every integer that the crate binds, a count, a
	/// position, or a value of a die, is no less than the least.
	///
	/// # Parameters
	/// - `number`: The integer.
	///
	/// # Returns
	/// The value.
	pub fn number(number: impl TryInto<i64>) -> Self
	{
		Self::Number(number.try_into().unwrap_or(i64::MAX))
	}

	/// Answer the kind of the value.
	///
	/// # Returns
	/// The [kind](Kind) of placeholder that the value may bind.
	pub fn kind(&self) -> Kind
	{
		match self
		{
			Self::Code(_) => Kind::Code,
			Self::Phrase(_) => Kind::Phrase,
			Self::Number(_) => Kind::Number
		}
	}
}

/// A value that `xDy` may show a person, which answers the [`Text`] that says
/// it. Every type that implements it renders that text in English as its
/// [`Display`].
///
/// # Examples
/// ```rust
/// use xdy::{EvaluationError, text::Localizable};
///
/// let error = EvaluationError::OptimizationFailed;
/// assert_eq!(error.text().message.id, "xdy-optimization-failed");
/// assert_eq!(error.text().to_string(), error.to_string());
/// ```
pub trait Localizable
{
	/// Answer the text that says the receiver.
	///
	/// # Returns
	/// The text.
	fn text(&self) -> Text;
}

/// Construct a [`Text`] of a message of the [catalog], binding each argument
/// by the name of its placeholder: `text!(catalog::BAD_ARITY, expected =
/// Value::number(2), given = Value::number(1))`.
macro_rules! text {
	($message:expr) => {
		$crate::text::Text::fixed(&$message)
	};
	($message:expr, $($name:ident = $value:expr),+ $(,)?) => {
		$crate::text::Text::new(
			&$message,
			vec![$($crate::text::Arg::new(stringify!($name), $value)),+]
		)
	};
}

pub(crate) use text;

/// Answer the phrase that says a span of source text: `3..5`.
///
/// # Parameters
/// - `span`: The span.
///
/// # Returns
/// The phrase, as a value.
pub(crate) fn span(span: crate::SourceSpan) -> Value
{
	Value::phrase(text!(
		catalog::SPAN,
		start = Value::number(span.start),
		end = Value::number(span.end)
	))
}

////////////////////////////////////////////////////////////////////////////////
//                                 Rendering.                                 //
////////////////////////////////////////////////////////////////////////////////

/// A segment of a [template](Message::template).
#[derive(Debug, Copy, Clone, PartialEq, Eq)]
enum Segment
{
	/// Literal text, rendered as written.
	Literal(&'static str),

	/// A placeholder, `«name: Kind»`.
	Placeholder
	{
		/// The name of the placeholder.
		name: &'static str,

		/// The kind of the placeholder.
		kind: Kind
	}
}

/// Split a template into its segments. A `«` that no `»` closes, and a
/// placeholder that names no kind, are literal text, so that splitting never
/// fails; the catalog holds neither, which its tests ensure.
///
/// # Parameters
/// - `template`: The template.
///
/// # Returns
/// The segments, in the order written.
fn segments(template: &'static str) -> impl Iterator<Item = Segment>
{
	let mut rest = template;
	std::iter::from_fn(move || {
		if rest.is_empty()
		{
			return None
		}
		let Some(open) = rest.find('«')
		else
		{
			let literal = rest;
			rest = "";
			return Some(Segment::Literal(literal))
		};
		if open > 0
		{
			let literal = &rest[..open];
			rest = &rest[open..];
			return Some(Segment::Literal(literal))
		}
		let body = &rest['«'.len_utf8()..];
		let placeholder = body.find('»').and_then(|close| {
			let (name, kind) = body[..close].split_once(':')?;
			let kind = Kind::from_spelling(kind.trim())?;
			Some((name.trim(), kind, close))
		});
		match placeholder
		{
			Some((name, kind, close)) =>
			{
				rest = &body[close + '»'.len_utf8()..];
				Some(Segment::Placeholder { name, kind })
			},
			None =>
			{
				let literal = &rest[..'«'.len_utf8()];
				rest = body;
				Some(Segment::Literal(literal))
			}
		}
	})
}

impl Display for Text
{
	fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result
	{
		for segment in segments(self.message.template)
		{
			match segment
			{
				Segment::Literal(literal) => f.write_str(literal)?,
				Segment::Placeholder { name, kind } => match self.arg(name)
				{
					Some(value) => write!(f, "{}", value)?,
					None => write!(f, "«{}: {:?}»", name, kind)?
				}
			}
		}
		Ok(())
	}
}

impl Display for Value
{
	fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result
	{
		match self
		{
			Self::Code(code) => f.write_str(code),
			Self::Phrase(text) => write!(f, "{}", text),
			Self::Number(number) => write!(f, "{}", number)
		}
	}
}

////////////////////////////////////////////////////////////////////////////////
//                                  Fluent.                                   //
////////////////////////////////////////////////////////////////////////////////

/// Write the [catalog](CATALOG) as a [Fluent](https://projectfluent.org)
/// resource, in English: one message per entry, its id the message's
/// [id](Message::id), and each placeholder `«name: Kind»` a variable reference
/// `{ $name }`. A host that keeps its translations in Fluent may translate the
/// resource, then render a [`Text`] by formatting its message's id with its
/// arguments, each [phrase](Value::Phrase) rendered first and passed as a
/// string, and each [number](Value::Number) passed as a number.
///
/// # Returns
/// The resource, one line per message, in the order of the catalog.
///
/// # Examples
/// ```rust
/// let source = xdy::text::fluent_source();
/// assert!(source.contains(
///     "xdy-bad-arity = expected { $expected } arguments but received \
///      { $given }\n"
/// ));
/// ```
pub fn fluent_source() -> String
{
	let mut source = String::new();
	for message in CATALOG
	{
		source.push_str(message.id);
		source.push_str(" = ");
		for segment in segments(message.template)
		{
			match segment
			{
				Segment::Literal(literal) => source.push_str(literal),
				Segment::Placeholder { name, .. } =>
				{
					source.push_str("{ $");
					source.push_str(name);
					source.push_str(" }");
				}
			}
		}
		source.push('\n');
	}
	source
}
