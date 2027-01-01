//! Zero-regex code tokenizer — parity with `retrieval/tokenizer.py` in code mode.
//!
//! Pipeline (exactly the Python one): runs of `[A-Za-z0-9_]+` → identifier split by four boundary rules applied in
//! sequence (acronym→Word `HTTPServer`, lower/digit→Upper `readFile`, letter→digit `utf8`, digit→letter `md5`), `_` →
//! space, whitespace split, lowercase; the whole stripped run is emitted first when the split produced parts; consecutive
//! duplicates are dropped; stopwords are dropped unless they are programming keywords.

use std::collections::HashSet;

use pyo3::prelude::*;

const STOPWORDS: &str = "a an the and or of to in on at by for with from as is are be this that these those it its into than then there here was were will would can could should have has had do does did not no yes you your we they he she i me my our us them their but so if else while";
const CODE_KEYWORDS: &str = "false none true and as assert async await break class continue def del elif else except finally for from global if import in is lambda nonlocal not or pass raise return try while with yield self cls const let var new this typeof instanceof of export import default extends constructor null undefined function return switch case catch throw try finally do void enum interface type implements fn pub struct impl use mod match where trait mut ref move unsafe dyn loop func package go chan defer map range select throws throw static public private protected virtual override namespace using template typename union extern inline signed unsigned long short int float double char bool auto register volatile goto sizeof select insert update delete join inner left right outer on group order having limit offset values set create drop alter table index view distinct union all echo exit between exists like then fi done case esac local export source alias unset trap read test";

fn word_set(text: &'static str) -> HashSet<&'static str> {
    text.split_whitespace().collect()
}

fn stopwords() -> &'static HashSet<&'static str> {
    static CELL: std::sync::OnceLock<HashSet<&'static str>> = std::sync::OnceLock::new();
    CELL.get_or_init(|| word_set(STOPWORDS))
}

fn code_keywords() -> &'static HashSet<&'static str> {
    static CELL: std::sync::OnceLock<HashSet<&'static str>> = std::sync::OnceLock::new();
    CELL.get_or_init(|| word_set(CODE_KEYWORDS))
}

fn is_upper(c: char) -> bool {
    c.is_ascii_uppercase()
}
fn is_lower(c: char) -> bool {
    c.is_ascii_lowercase()
}
fn is_digit(c: char) -> bool {
    c.is_ascii_digit()
}
fn is_letter(c: char) -> bool {
    c.is_ascii_alphabetic()
}

/// Insert a space after position `i` whenever `pred(s[i], s[i+1])` holds (one pass, on the current buffer).
fn split_where(s: Vec<char>, pred: impl Fn(char, char) -> bool) -> Vec<char> {
    let mut out = Vec::with_capacity(s.len() + 4);
    for i in 0..s.len() {
        out.push(s[i]);
        if i + 1 < s.len() && pred(s[i], s[i + 1]) {
            out.push(' ');
        }
    }
    out
}

/// `([A-Z]+)([A-Z][a-z])`: a run of ≥2 uppercase letters followed by a lowercase letter splits before its last uppercase.
fn split_acronym(s: Vec<char>) -> Vec<char> {
    let mut out = Vec::with_capacity(s.len() + 2);
    for i in 0..s.len() {
        out.push(s[i]);
        if i + 2 < s.len() && is_upper(s[i]) && is_upper(s[i + 1]) && is_lower(s[i + 2]) {
            out.push(' ');
        }
    }
    out
}

/// Split one identifier run into lowercased sub-tokens (`tokenizer.split_identifier`).
pub fn split_identifier(raw: &str) -> Vec<String> {
    let s: Vec<char> = raw.chars().collect();
    let s = split_acronym(s);
    let s = split_where(s, |a, b| (is_lower(a) || is_digit(a)) && is_upper(b));
    let s = split_where(s, |a, b| is_letter(a) && is_digit(b));
    let s = split_where(s, |a, b| is_digit(a) && is_letter(b));
    let joined: String = s.into_iter().map(|c| if c == '_' { ' ' } else { c }).collect();
    joined.split_whitespace().map(|w| w.to_lowercase()).collect()
}

fn keep(token: &str) -> bool {
    !stopwords().contains(token) || code_keywords().contains(token)
}

/// Ordered token list for `text` in code mode — the Rust twin of `Tokenizer(mode="code").tokenize(text)`.
#[pyfunction]
pub fn tokenize_code(text: &str) -> Vec<String> {
    let mut out: Vec<String> = Vec::new();
    let mut run = String::new();
    let mut flush = |run: &mut String, out: &mut Vec<String>| {
        if run.is_empty() {
            return;
        }
        let raw = run.clone();
        run.clear();
        let whole: String = raw.trim_matches('_').to_lowercase();
        let parts = split_identifier(&raw);
        let tokens: Vec<String> = if parts != vec![whole.clone()] {
            let mut t = Vec::with_capacity(parts.len() + 1);
            t.push(whole);
            t.extend(parts);
            t
        } else {
            parts
        };
        let mut previous: Option<String> = None;
        for token in tokens {
            if token.is_empty() || previous.as_deref() == Some(token.as_str()) {
                continue;
            }
            previous = Some(token.clone());
            if keep(&token) {
                out.push(token);
            }
        }
    };
    for c in text.chars() {
        if c.is_ascii_alphanumeric() || c == '_' {
            run.push(c);
        } else {
            flush(&mut run, &mut out);
        }
    }
    flush(&mut run, &mut out);
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn splits_like_python() {
        assert_eq!(split_identifier("HTTPServer"), vec!["http", "server"]);
        assert_eq!(split_identifier("readFile2"), vec!["read", "file", "2"]);
        assert_eq!(split_identifier("md5sum"), vec!["md", "5", "sum"]);
        assert_eq!(split_identifier("utf8"), vec!["utf", "8"]);
        assert_eq!(split_identifier("snake_case_name"), vec!["snake", "case", "name"]);
    }

    #[test]
    fn tokenizes_code_mode() {
        assert_eq!(tokenize_code("def readFile(path): return self.cache[path]"),
                   vec!["def", "readfile", "read", "file", "path", "return", "self", "cache", "path"]);  // whole identifier first, then its parts — exactly like the Python tokenizer
    }
}
