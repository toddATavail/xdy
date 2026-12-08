//! # Text tests
//!
//! Herein are the tests for the [text](crate::text) module and its
//! [catalog](crate::text::catalog): that every message has a well-formed,
//! unique id and template, that every message is used, that the Fluent
//! rendering of the catalog is complete, and that every localizable type
//! renders its text as its `Display`. The module also holds the published
//! language reference to the README that shows it.

use std::{collections::HashSet, fs, path::Path};

use pretty_assertions::assert_eq;

use crate::{
	Assembler, EvaluationError, FunctionError, GRAMMAR, LANGUAGE, Parser,
	compile,
	diagnostics::{DiagnosticKind, diagnose},
	text::{Kind, Localizable, catalog::CATALOG, fluent_source}
};

////////////////////////////////////////////////////////////////////////////////
//                                 Catalog.                                   //
////////////////////////////////////////////////////////////////////////////////

/// Ensure that every id of the catalog is unique and spelled as a Fluent
/// identifier with the `xdy-` prefix.
#[test]
fn test_catalog_ids()
{
	let mut seen = HashSet::new();
	for message in CATALOG
	{
		assert!(seen.insert(message.id), "duplicate id: {}", message.id);
		let rest = message.id.strip_prefix("xdy-");
		assert!(
			rest.is_some_and(|rest| !rest.is_empty()
				&& rest.chars().all(|c| c.is_ascii_lowercase()
					|| c.is_ascii_digit()
					|| c == '-')),
			"malformed id: {}",
			message.id
		);
	}
}

/// Ensure that every template of the catalog is well formed: its guillemets
/// balance, each placeholder names an identifier and a known kind, and it
/// holds no brace.
#[test]
fn test_catalog_templates()
{
	for message in CATALOG
	{
		let template = message.template;
		assert!(
			!template.contains(['{', '}']),
			"brace in the template of {}: {:?}",
			message.id,
			template
		);
		let mut rest = template;
		let mut placeholders = 0;
		while let Some(open) = rest.find(['«', '»'])
		{
			assert!(
				rest[open..].starts_with('«'),
				"unopened `»` in the template of {}",
				message.id
			);
			let body = &rest[open + '«'.len_utf8()..];
			let close = body.find('»').unwrap_or_else(|| {
				panic!("unclosed `«` in the template of {}", message.id)
			});
			let inner = &body[..close];
			assert!(
				!inner.contains('«'),
				"nested `«` in the template of {}",
				message.id
			);
			let (name, kind) = inner.split_once(':').unwrap_or_else(|| {
				panic!("untyped placeholder in the template of {}", message.id)
			});
			let name = name.trim();
			assert!(
				name.starts_with(|c: char| c.is_ascii_lowercase())
					&& name.chars().all(|c| c.is_ascii_lowercase()
						|| c.is_ascii_digit()
						|| c == '_'),
				"malformed placeholder name {:?} in the template of {}",
				name,
				message.id
			);
			assert!(
				Kind::from_spelling(kind.trim()).is_some(),
				"unknown kind {:?} in the template of {}",
				kind,
				message.id
			);
			placeholders += 1;
			rest = &body[close + '»'.len_utf8()..];
		}
		assert_eq!(
			message.placeholders().count(),
			placeholders,
			"placeholders of {}",
			message.id
		);
	}
}

/// Ensure that every message of the catalog is used somewhere in the crate's
/// source, outside the catalog itself and the tests.
#[test]
fn test_catalog_messages_are_used()
{
	let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
	let catalog = fs::read_to_string(root.join("text/catalog.rs")).unwrap();
	let names = catalog
		.lines()
		.filter_map(|line| {
			let line = line.strip_prefix('\t')?;
			let (name, _) = line.split_once(" =")?;
			name.chars()
				.all(|c| {
					c.is_ascii_uppercase() || c.is_ascii_digit() || c == '_'
				})
				.then_some(name)
		})
		.filter(|name| *name != "CATALOG")
		.collect::<Vec<_>>();
	assert_eq!(names.len(), CATALOG.len());
	let mut sources = String::new();
	let mut pending = vec![root.clone()];
	while let Some(path) = pending.pop()
	{
		for entry in fs::read_dir(&path).unwrap()
		{
			let path = entry.unwrap().path();
			if path.is_dir()
			{
				if path != root.join("tests")
				{
					pending.push(path);
				}
			}
			else if path.extension().is_some_and(|e| e == "rs")
				&& path != root.join("text/catalog.rs")
			{
				sources.push_str(&fs::read_to_string(&path).unwrap());
			}
		}
	}
	let unused = names
		.into_iter()
		.filter(|name| !sources.contains(&format!("catalog::{}", name)))
		.collect::<Vec<_>>();
	assert_eq!(unused, Vec::<&str>::new());
}

/// Ensure that [`fluent_source`] writes one message per entry of the catalog,
/// each keyed by its id, with every placeholder as a variable reference.
#[test]
fn test_fluent_source()
{
	let source = fluent_source();
	let lines = source.lines().collect::<Vec<_>>();
	assert_eq!(lines.len(), CATALOG.len());
	for (line, message) in lines.iter().zip(CATALOG)
	{
		let value = line
			.strip_prefix(message.id)
			.and_then(|rest| rest.strip_prefix(" = "))
			.unwrap_or_else(|| panic!("malformed line: {:?}", line));
		assert!(!value.contains(['«', '»']), "unconverted: {:?}", line);
		for (name, _) in message.placeholders()
		{
			assert!(
				value.contains(&format!("{{ ${} }}", name)),
				"missing `{}` in {:?}",
				name,
				line
			);
		}
	}
}

////////////////////////////////////////////////////////////////////////////////
//                              Localizable.                                  //
////////////////////////////////////////////////////////////////////////////////

/// Ensure that a parse error's `Display` begins with its text, then shows the
/// line it lies on.
#[test]
fn test_parse_error_text()
{
	let error = Parser::parse("3D +").unwrap_err();
	let text = error.text();
	assert_eq!(text.message.id, "xdy-parse-error");
	assert!(error.to_string().starts_with(&format!("{}\n", text)));
}

/// Ensure that a compilation error's `Display` is its text.
#[test]
fn test_compilation_error_text()
{
	let error = compile("{x}, {x}: {x}").unwrap_err();
	assert_eq!(error.text().message.id, "xdy-duplicate-parameter");
	assert_eq!(error.to_string(), error.text().to_string());
	assert_eq!(
		error.to_string(),
		"duplicate parameter 'x' at 6..7 (first declared at 1..2)"
	);
}

/// Ensure that an evaluation error's `Display` is its text, and that its
/// numbers are bound as numbers.
#[test]
fn test_evaluation_error_text()
{
	let error = EvaluationError::BadArity {
		expected: 2,
		given: 1
	};
	let text = error.text();
	assert_eq!(text.message.id, "xdy-bad-arity");
	assert_eq!(text.arg("expected"), Some(&crate::text::Value::Number(2)));
	assert_eq!(error.to_string(), text.to_string());
	assert_eq!(error.to_string(), "expected 2 arguments but received 1");
}

/// Ensure that a function error's `Display` is its text, prefixed by the
/// index of the instruction where it lies in one.
#[test]
fn test_function_error_text()
{
	let error = FunctionError::RegisterOutOfBounds {
		index: 3,
		register_count: 2,
		instruction: 4
	};
	assert_eq!(error.text().message.id, "xdy-at-instruction");
	assert_eq!(error.to_string(), error.text().to_string());
	assert_eq!(
		error.to_string(),
		"instruction 4: register @3 exceeds declared register count r#2"
	);
	let error = FunctionError::MissingReturn;
	assert_eq!(error.to_string(), "the function has no return");
}

/// Ensure that an assembly error's `Display` is its text.
#[test]
fn test_assembly_error_text()
{
	let error = Assembler::assemble("nonsense").unwrap_err();
	assert_eq!(error.text().message.id, "xdy-assembly-error");
	assert_eq!(error.to_string(), error.text().to_string());
}

/// Ensure that the kind of a diagnostic and the diagnostic's message,
/// labels, and descriptions are texts of the catalog.
#[test]
fn test_diagnostic_text()
{
	let result = diagnose("{x}, {x}: {x}");
	let diagnostic = &result.diagnostics[0];
	assert!(matches!(
		diagnostic.kind,
		DiagnosticKind::DuplicateParameter { .. }
	));
	assert_eq!(
		diagnostic.kind.text().message.id,
		"xdy-kind-duplicate-parameter"
	);
	assert_eq!(diagnostic.kind.to_string(), "duplicate parameter `x`");
	assert_eq!(
		diagnostic.message.message.id,
		"xdy-parameter-declared-twice"
	);
	assert_eq!(
		diagnostic.related[0].message.message.id,
		"xdy-label-first-declared"
	);
	assert_eq!(
		diagnostic.suggestions[0].description.message.id,
		"xdy-fix-rename-duplicate-parameter"
	);
	let result = diagnose("3D");
	let placeholder =
		&result.diagnostics[0].suggestions[0].edits[0].placeholders[0];
	assert_eq!(placeholder.description.to_string(), "face count");
	assert_eq!(
		placeholder
			.valid_kinds
			.iter()
			.map(ToString::to_string)
			.collect::<Vec<_>>(),
		["integer", "{variable}", "(expression)"]
	);
}

////////////////////////////////////////////////////////////////////////////////
//                          Language reference.                               //
////////////////////////////////////////////////////////////////////////////////

/// Ensure that the project README shows the language reference verbatim,
/// beneath its heading.
#[test]
fn test_readme_shows_language()
{
	let readme = include_str!("../../../README.md");
	assert!(
		readme.contains(&format!("## Language features\n\n{}", LANGUAGE)),
		"README.md does not show doc/language.md verbatim"
	);
}

/// Ensure that the grammar is the EBNF of the language, beginning with its
/// start symbol.
#[test]
fn test_grammar()
{
	assert!(GRAMMAR.starts_with("<function> ::="));
	assert!(GRAMMAR.contains("<dice> ::="));
}
