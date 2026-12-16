//! Search tokenization for prose that contains LaTeX.
//!
//! Indexed text and queries go through the same functions, so a query written as plain words
//! ("alpha_L"), as LaTeX (`\alpha_{\mathrm{L}}`) or copied from a PDF (`α_L`) produces the same tokens.
//!
//! Rules (all covered by tests):
//! - everything is lowercased; Greek letters become their names (`ρ` and `\rho` -> `rho`);
//! - LaTeX layout noise is dropped (`\left`, `\right`, `\frac`, `\mathrm`, spacing); the *contents*
//!   of dropped wrappers are kept, so `\mathrm{d}R` still yields `d`, `r`;
//! - in math, each letter is its own token, except inside `\text{..}`/`\mathrm{..}`/`\operatorname{..}`
//!   where a letter run is one word (`\mathrm{vap}` -> `vap`);
//! - a subscript/superscript also yields a compound token: `\alpha_{\mathrm{L}}` -> `alpha`, `l`,
//!   `alpha_l`; `R^{2}` -> `r`, `2`, `r_sup_2`;
//! - bold and accents do not change tokens (`\boldsymbol{u}`, `\widetilde{p}` -> `u`, `p`), because for
//!   search they should match; the one exception is the over-dot, kept as `dot` (a rate, `\dot{m}`).

/// Greek letter (any case, incl. common variants) -> lowercase ASCII name.
fn greek_name(c: char) -> Option<&'static str> {
    let l = c.to_lowercase().next().unwrap_or(c);
    Some(match l {
        'α' => "alpha",
        'β' => "beta",
        'γ' => "gamma",
        'δ' => "delta",
        'ε' | 'ϵ' => "epsilon",
        'ζ' => "zeta",
        'η' => "eta",
        'θ' | 'ϑ' => "theta",
        'ι' => "iota",
        'κ' => "kappa",
        'λ' => "lambda",
        'μ' | 'µ' => "mu",
        'ν' => "nu",
        'ξ' => "xi",
        'ο' => "omicron",
        'π' | 'ϖ' => "pi",
        'ρ' | 'ϱ' => "rho",
        'σ' | 'ς' => "sigma",
        'τ' => "tau",
        'υ' => "upsilon",
        'φ' | 'ϕ' => "phi",
        'χ' => "chi",
        'ψ' => "psi",
        'ω' => "omega",
        _ => return None,
    })
}

/// LaTeX commands that are layout/typography only: dropped, their arguments are still read.
const STOP: &[&str] = &[
    "left",
    "right",
    "big",
    "bigg",
    "bigl",
    "bigr",
    "biggl",
    "biggr",
    "Big",
    "Bigg",
    "Bigl",
    "Bigr",
    "Biggl",
    "Biggr",
    "frac",
    "dfrac",
    "tfrac",
    "mathbf",
    "mathbb",
    "mathcal",
    "mathfrak",
    "boldsymbol",
    "bm",
    "cdot",
    "cdots",
    "ldots",
    "dots",
    "times",
    "quad",
    "qquad",
    "array",
    "cases",
    "aligned",
    "align",
    "matrix",
    "pmatrix",
    "hline",
    "limits",
    "nolimits",
    "displaystyle",
    "textstyle",
    "nonumber",
    "vphantom",
    "hphantom",
    "phantom",
    "widetilde",
    "widehat",
    "tilde",
    "hat",
    "bar",
    "overline",
    "underline",
    "vec",
    "check",
    "acute",
    "grave",
    "breve",
    "leq",
    "le",
    "geq",
    "ge",
    "neq",
    "ne",
    "approx",
    "sim",
    "equiv",
    "propto",
    "to",
    "rightarrow",
    "leftarrow",
    "Rightarrow",
    "Leftarrow",
    "mid",
    "parallel",
    "perp",
    "pm",
    "mp",
    "ell",
];

/// Wrappers whose argument is read as words (a letter run is one token), not single letters.
const WORD_WRAPPERS: &[&str] = &[
    "text",
    "textrm",
    "textit",
    "textbf",
    "textsf",
    "texttt",
    "mathrm",
    "mathit",
    "mathsf",
    "mathtt",
    "operatorname",
];

fn canon(name: &str) -> String {
    match name {
        "varepsilon" => "epsilon",
        "vartheta" => "theta",
        "varrho" => "rho",
        "varphi" => "phi",
        "varpi" => "pi",
        "varsigma" => "sigma",
        n => return n.to_lowercase(),
    }
    .to_string()
}

struct Lx {
    c: Vec<char>,
    i: usize,
    out: Vec<String>,
    /// Last real (non-compound) token, the base a following `_`/`^` attaches to.
    last: Option<String>,
}

impl Lx {
    fn peek(&self) -> Option<char> {
        self.c.get(self.i).copied()
    }

    fn skip_ws(&mut self) {
        while self.peek().is_some_and(char::is_whitespace) {
            self.i += 1;
        }
    }

    fn push(&mut self, tok: String) {
        self.last = Some(tok.clone());
        self.out.push(tok);
    }

    /// Consume `{...}` (balanced) and return its raw text; no-op if not at `{`.
    fn skip_group(&mut self) -> String {
        let mut text = String::new();
        if self.peek() != Some('{') {
            return text;
        }
        self.i += 1;
        let mut depth = 1;
        while let Some(ch) = self.peek() {
            self.i += 1;
            match ch {
                '{' => depth += 1,
                '}' => {
                    depth -= 1;
                    if depth == 0 {
                        break;
                    }
                }
                _ => {}
            }
            text.push(ch);
        }
        text
    }

    fn seq(&mut self, word: bool, in_group: bool) {
        while let Some(ch) = self.peek() {
            match ch {
                '}' => {
                    self.i += 1;
                    if in_group {
                        return;
                    }
                }
                '{' => {
                    self.i += 1;
                    self.seq(word, true);
                }
                '\\' => self.command(word),
                '_' | '^' => self.script(ch == '^', word),
                c if c.is_ascii_digit() => self.number(),
                c if c.is_alphabetic() => self.letters(word),
                _ => self.i += 1,
            }
        }
    }

    fn number(&mut self) {
        let mut n = String::new();
        while let Some(ch) = self.peek() {
            if ch.is_ascii_digit()
                || (ch == '.'
                    && self.c.get(self.i + 1).is_some_and(char::is_ascii_digit)
                    && !n.is_empty())
            {
                n.push(ch);
                self.i += 1;
            } else {
                break;
            }
        }
        self.push(n);
    }

    fn letters(&mut self, word: bool) {
        let ch = self.c[self.i];
        if let Some(g) = greek_name(ch) {
            self.i += 1;
            self.push(g.to_string());
        } else if word {
            let mut w = String::new();
            while let Some(c) = self.peek() {
                if c.is_alphanumeric() && greek_name(c).is_none() {
                    w.extend(c.to_lowercase());
                    self.i += 1;
                } else {
                    break;
                }
            }
            self.push(w);
        } else {
            self.i += 1;
            self.push(ch.to_lowercase().collect());
        }
    }

    fn command(&mut self, word: bool) {
        self.i += 1; // the backslash
        if !self.peek().is_some_and(char::is_alphabetic) {
            self.i += 1; // \, \; \{ \\ ...
            return;
        }
        let mut name = String::new();
        while let Some(ch) = self.peek().filter(|c| c.is_ascii_alphabetic()) {
            name.push(ch);
            self.i += 1;
        }
        match name.as_str() {
            "begin" | "end" => {
                self.skip_ws();
                let env = self.skip_group();
                if name == "begin" && env == "array" {
                    self.skip_ws();
                    self.skip_group();
                }
            }
            "tag" | "label" => {
                self.skip_ws();
                self.skip_group();
            }
            n if WORD_WRAPPERS.contains(&n) => {
                self.skip_ws();
                if self.peek() == Some('{') {
                    self.i += 1;
                    self.seq(true, true);
                }
            }
            "dot" | "ddot" => self.push("dot".to_string()),
            n if STOP.contains(&n) => {}
            n => {
                let _ = word;
                self.push(canon(n));
            }
        }
    }

    fn script(&mut self, sup: bool, word: bool) {
        self.i += 1; // _ or ^
        self.skip_ws();
        let base = self.last.clone();
        let start = self.out.len();
        match self.peek() {
            Some('{') => {
                self.i += 1;
                self.seq(word, true);
            }
            Some('\\') => self.command(word),
            Some(c) if c.is_ascii_digit() => {
                self.i += 1;
                self.push(c.to_string());
            }
            Some(c) if c.is_alphabetic() => {
                self.letters(false);
            }
            _ => {}
        }
        let sub: Vec<String> = self.out[start..].to_vec();
        if let Some(b) = &base
            && !sub.is_empty()
            && sub.len() <= 2
        {
            let joined = sub.join("_");
            self.out.push(if sup {
                format!("{b}_sup_{joined}")
            } else {
                format!("{b}_{joined}")
            });
        }
        self.last = base;
    }
}

/// Tokens for a bare LaTeX string (an equation block).
pub fn tokenize_latex(s: &str) -> Vec<String> {
    let mut lx = Lx {
        c: s.chars().collect(),
        i: 0,
        out: Vec::new(),
        last: None,
    };
    lx.seq(false, false);
    lx.out.into_iter().filter(|t| !t.is_empty()).collect()
}

#[derive(Default)]
struct Words {
    cur: String,
    greek_open: bool,
}

impl Words {
    fn flush(&mut self, out: &mut Vec<String>) {
        self.greek_open = false;
        let w = self.cur.trim_matches('_').to_string();
        self.cur.clear();
        if w.is_empty() {
            return;
        }
        if w.contains('_') {
            let parts: Vec<String> = w
                .split('_')
                .filter(|p| !p.is_empty())
                .map(String::from)
                .collect();
            out.push(w);
            out.extend(parts);
        } else {
            out.push(w);
        }
    }
}

fn find(c: &[char], from: usize, pat: &[char]) -> Option<usize> {
    (from..c.len().saturating_sub(pat.len() - 1)).find(|&j| c[j..j + pat.len()] == *pat)
}

/// A math span starting at `i`: (inner text, index just after the closing delimiter).
fn math_span(c: &[char], i: usize) -> Option<(String, usize)> {
    let two = |a: char, b: char| c.get(i) == Some(&a) && c.get(i + 1) == Some(&b);
    let inner = |from: usize, to: usize| c[from..to].iter().collect::<String>();
    if two('$', '$') {
        return find(c, i + 2, &['$', '$']).map(|j| (inner(i + 2, j), j + 2));
    }
    if c.get(i) == Some(&'$') {
        let j = find(c, i + 1, &['$'])?;
        let ok = j > i + 1 && !c[i + 1].is_whitespace() && !c[j - 1].is_whitespace();
        return ok.then(|| (inner(i + 1, j), j + 1));
    }
    if two('\\', '[') {
        return find(c, i + 2, &['\\', ']']).map(|j| (inner(i + 2, j), j + 2));
    }
    if two('\\', '(') {
        return find(c, i + 2, &['\\', ')']).map(|j| (inner(i + 2, j), j + 2));
    }
    None
}

/// Tokens for prose that may contain `$..$`, `$$..$$`, `\[..\]` or `\(..\)` math.
pub fn tokenize_text(s: &str) -> Vec<String> {
    let c: Vec<char> = s.chars().collect();
    let (mut out, mut w, mut i) = (Vec::new(), Words::default(), 0usize);
    while i < c.len() {
        if let Some((inner, next)) = math_span(&c, i) {
            w.flush(&mut out);
            out.extend(tokenize_latex(&inner));
            i = next;
            continue;
        }
        let ch = c[i];
        i += 1;
        if let Some(name) = greek_name(ch) {
            w.flush(&mut out);
            w.cur.push_str(name);
            w.greek_open = true;
        } else if ch == '_' {
            if !w.cur.is_empty() {
                w.cur.push('_');
                w.greek_open = false;
            }
        } else if ch.is_alphanumeric() {
            if w.greek_open {
                w.flush(&mut out);
            }
            w.cur.extend(ch.to_lowercase());
        } else {
            w.flush(&mut out);
        }
    }
    w.flush(&mut out);
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn t(s: &str) -> Vec<String> {
        tokenize_text(s)
    }
    fn l(s: &str) -> Vec<String> {
        tokenize_latex(s)
    }
    fn has(v: &[String], x: &str) -> bool {
        v.iter().any(|y| y == x)
    }

    // ---- prose ----

    #[test]
    fn prose_is_lowercased_and_split_on_punctuation() {
        assert_eq!(
            t("Bubble-growth Rates, 1970!"),
            vec!["bubble", "growth", "rates", "1970"]
        );
    }

    #[test]
    fn empty_and_punctuation_only_give_no_tokens() {
        assert!(t("").is_empty());
        assert!(t(" ,.;: ").is_empty());
        assert!(l("").is_empty());
    }

    #[test]
    fn unicode_letters_survive_and_greek_is_named() {
        assert_eq!(t("naïve"), vec!["naïve"]);
        assert_eq!(t("ρ and Δp"), vec!["rho", "and", "delta", "p"]);
    }

    #[test]
    fn underscore_words_also_emit_their_parts() {
        let v = t("alpha_L");
        assert!(
            has(&v, "alpha_l") && has(&v, "alpha") && has(&v, "l"),
            "{v:?}"
        );
    }

    // ---- math spans inside prose ----

    #[test]
    fn inline_math_is_tokenized_as_latex() {
        let v = t(r"where $\alpha_{\mathrm{L}}$ is the liquid fraction");
        for x in [
            "where", "alpha", "l", "alpha_l", "is", "the", "liquid", "fraction",
        ] {
            assert!(has(&v, x), "missing {x}: {v:?}");
        }
    }

    #[test]
    fn all_math_delimiters_are_recognised() {
        for s in [r"$x_1$", r"$$x_1$$", r"\[x_1\]", r"\(x_1\)"] {
            let v = t(s);
            assert!(has(&v, "x") && has(&v, "x_1"), "{s}: {v:?}");
            assert!(!has(&v, "$"), "{s}: {v:?}");
        }
    }

    #[test]
    fn unterminated_math_does_not_panic_or_swallow_prose() {
        let v = t("costs $5 and more");
        assert!(has(&v, "costs") || has(&v, "5"), "{v:?}");
        let _ = t(r"\[ x");
        let _ = t("$$");
    }

    // ---- latex ----

    #[test]
    fn latex_is_invariant_to_spacing_and_sizing_commands() {
        let a = l(r"\frac{\partial u}{\partial t}");
        let b = l(r"\frac { \partial   u } { \partial\, t }");
        let c = l(r"\left( \frac{\partial u}{\partial t} \right)");
        assert_eq!(a, b);
        assert_eq!(a, c);
    }

    #[test]
    fn latex_commands_become_names_and_noise_is_dropped() {
        let v = l(r"\frac{\partial u}{\partial t} + \nabla \cdot (\rho \boldsymbol{u})");
        for x in ["partial", "u", "t", "nabla", "rho"] {
            assert!(has(&v, x), "missing {x}: {v:?}");
        }
        for x in ["frac", "cdot", "boldsymbol", "left", "right"] {
            assert!(!has(&v, x), "noise {x} kept: {v:?}");
        }
    }

    #[test]
    fn font_wrapper_content_is_kept_and_text_groups_are_words() {
        let v = l(r"S_{\mathrm{vap}} + \mathrm{d}R + \text{Sc}_{\text{t}}");
        for x in ["s", "vap", "s_vap", "d", "r", "sc", "t", "sc_t"] {
            assert!(has(&v, x), "missing {x}: {v:?}");
        }
        assert!(!has(&v, "mathrm") && !has(&v, "text"));
    }

    #[test]
    fn bold_and_plain_symbols_tokenize_identically() {
        assert_eq!(l(r"\boldsymbol{u}"), l("u"));
        assert_eq!(l(r"\widetilde{p}"), l("p"));
    }

    #[test]
    fn over_dot_is_kept_as_a_token() {
        let v = l(r"\dot{m}");
        assert!(has(&v, "m") && has(&v, "dot"), "{v:?}");
    }

    #[test]
    fn sub_and_superscripts_emit_compound_tokens() {
        let v = l(r"R^{2} + u_{r=R} + x^2");
        for x in ["r_sup_2", "x_sup_2", "u"] {
            assert!(has(&v, x), "missing {x}: {v:?}");
        }
        assert!(has(&v, "2"));
    }

    #[test]
    fn long_subscripts_do_not_make_compound_noise() {
        let v = l(r"u_{\mathrm{drift},\mathrm{B}\,x\,y}");
        assert!(has(&v, "u") && has(&v, "drift") && has(&v, "b"));
        assert!(
            !v.iter()
                .any(|x| x.starts_with("u_") && x.matches('_').count() > 2),
            "{v:?}"
        );
    }

    #[test]
    fn numbers_and_decimals_are_tokens() {
        let v = l(r"C_{vap} = 3.5 \times 10^{4}");
        assert!(has(&v, "3.5") && has(&v, "10") && has(&v, "4"), "{v:?}");
    }

    #[test]
    fn query_forms_of_the_same_symbol_agree() {
        // the point of the module: plain, LaTeX and unicode spellings share tokens
        let plain = t("alpha_L");
        let tex = t(r"$\alpha_{\mathrm{L}}$");
        let uni = t("α_L");
        for v in [&tex, &uni] {
            assert!(has(v, "alpha_l"), "{v:?}");
        }
        assert!(has(&plain, "alpha_l"));
    }

    #[test]
    fn real_equation_from_a_cfd_paper_tokenizes_without_panic() {
        let s = r"\frac{\partial \overline{\rho_{\mathrm{L}}} \widetilde{\alpha}}{\partial t} + \nabla \cdot (\overline{\rho_{\mathrm{L}}} \widetilde{\alpha} \widetilde{\boldsymbol{u}}) = \dot{m}_{\mathrm{L}} \left(1 + \alpha_{\mathrm{L}}\right).";
        let v = l(s);
        for x in ["partial", "rho", "rho_l", "alpha", "m", "m_l", "dot"] {
            assert!(has(&v, x), "missing {x}: {v:?}");
        }
    }
}
