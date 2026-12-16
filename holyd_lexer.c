/*
 * holyd_lexer.c  --  HolyD Lexer
 * Tokenizes HolyD source text into a stream of tokens.
 * Self-contained, C11, minimal includes.
 */

#include "holyd_types.h"
#include <stdarg.h>

#include <stdlib.h>
#include <string.h>
#include <ctype.h>
#include <stdio.h>

/* Forward declarations */
HDTokenType hd_lex_next(HDLexer *lex);
static void hd_skip_whitespace(HDLexer *lex);
static void hd_skip_comment(HDLexer *lex);

/* -- Keyword Table ------------------------------------------------ */

typedef struct {
    const char  *name;
    HDTokenType  type;
} HDKeyword;

static const HDKeyword hd_keywords[] = {
    /* Control flow */
    {"if",       HD_KW_IF},
    {"else",     HD_KW_ELSE},
    {"while",    HD_KW_WHILE},
    {"for",      HD_KW_FOR},
    {"do",       HD_KW_DO},
    {"switch",   HD_KW_SWITCH},
    {"case",     HD_KW_CASE},
    {"default",  HD_KW_DEFAULT},
    {"break",    HD_KW_BREAK},
    {"continue", HD_KW_CONTINUE},
    {"return",   HD_KW_RETURN},
    {"goto",     HD_KW_GOTO},

    /* HolyD type keywords */
    {"I0",       HD_KW_I0},
    {"I8",       HD_KW_I8},
    {"I16",      HD_KW_I16},
    {"I32",      HD_KW_I32},
    {"I64",      HD_KW_I64},
    {"U0",       HD_KW_U0},
    {"U8",       HD_KW_U8},
    {"U16",      HD_KW_U16},
    {"U32",      HD_KW_U32},
    {"U64",      HD_KW_U64},
    {"F64",      HD_KW_F64},
    {"Bool",     HD_KW_BOOL},

    /* C-compatible type keywords (aliases) */
    {"void",     HD_KW_U0},
    {"char",     HD_KW_I8},
    {"signed",   HD_KW_I32},
    {"short",    HD_KW_I16},
    {"int",      HD_KW_I32},
    {"long",     HD_KW_I64},
    {"unsigned", HD_KW_U32},
    {"short",    HD_KW_I16},
    {"char",     HD_KW_U8},
    {"float",    HD_KW_F32},
    {"double",   HD_KW_F64},
    {"bool",     HD_KW_BOOL},
    {"_Bool",    HD_KW_BOOL},
    {"auto",     HD_KW_AUTO},

    /* Struct/class */
    {"class",    HD_KW_CLASS},
    {"struct",   HD_KW_STRUCT},
    {"union",    HD_KW_UNION},
    {"typedef",  HD_KW_TYPEDEF},
    {"enum",     HD_KW_ENUM},

    /* Storage class */
    {"static",   HD_KW_STATIC},
    {"extern",   HD_KW_EXTERN},
    {"public",   HD_KW_PUBLIC},
    {"const",    HD_KW_CONST},
    {"volatile", HD_KW_VOLATILE},
    {"_Atomic",  HD_KW_ATOMIC},
    {"_Complex", HD_KW_COMPLEX},
    {"_Decimal32", HD_KW_DECIMAL32},
    {"_Decimal64", HD_KW_DECIMAL64},
    {"_Decimal128", HD_KW_DECIMAL128},
    {"__real__", HD_KW_REAL},
    {"__imag__", HD_KW_IMAG},
    {"inline",   HD_KW_INLINE},
    {"sizeof",   HD_KW_SIZEOF},
};

#define N_KEYWORDS (sizeof(hd_keywords) / sizeof(hd_keywords[0]))

/* -- Lexer Helpers ------------------------------------------------ */

static char hd_peek(const HDLexer *lex) {
    return lex->src[lex->pos];
}

static char hd_advance(HDLexer *lex) {
    char c = lex->src[lex->pos];
    lex->pos++;
    if (c == '\n') {
        lex->line++;
        lex->col = 0;
    } else {
        lex->col++;
    }
    return c;
}

static bool hd_is_at_end(const HDLexer *lex) {
    return lex->src[lex->pos] == '\0';
}

static void hd_lex_error(HDLexer *lex, const char *fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(lex->error, sizeof(lex->error), fmt, ap);
    va_end(ap);
    lex->has_error = true;
}

static HDTokenType hd_make_token(HDLexer *lex, HDTokenType type) {
    lex->tok.type = type;
    return type;
}

static HDTokenType hd_make_ident_or_keyword(HDLexer *lex, const char *text) {
    for (size_t i = 0; i < N_KEYWORDS; i++) {
        if (strcmp(text, hd_keywords[i].name) == 0) {
            return hd_make_token(lex, hd_keywords[i].type);
        }
    }
    strncpy(lex->tok.text, text, HD_MAX_TOKEN_LEN - 1);
    lex->tok.text[HD_MAX_TOKEN_LEN - 1] = '\0';
    return hd_make_token(lex, HD_TOK_IDENT);
}

/* -- Public API --------------------------------------------------- */

void hd_lex_init(HDLexer *lex, const char *source) {
    memset(lex, 0, sizeof(*lex));
    lex->src = source;
    lex->pos = 0;
    lex->line = 1;
    lex->col = 1;
    lex->has_error = false;
    lex->tok.type = HD_TOK_EOF;
    lex->tok.text[0] = '\0';
    hd_lex_next(lex);  /* Prime the first token */
}

static void hd_skip_whitespace(HDLexer *lex) {
    while (!hd_is_at_end(lex)) {
        char c = hd_peek(lex);
        if (c == ' ' || c == '\t' || c == '\r') {
            hd_advance(lex);
        } else if (c == '\n') {
            hd_advance(lex);
        } else {
            break;
        }
    }
}

/* Skip a comment starting at the character AFTER the initial '/'.
 * Handles both line comments and block comments.
 * C does not allow nested block comments, but we handle the common
 * case of comment-like text inside a block comment gracefully.
 * Does NOT skip comments inside string literals — the string scanner
 * runs first and consumes the whole literal. */
static void hd_skip_comment(HDLexer *lex) {
    if (hd_is_at_end(lex)) return;

    if (hd_peek(lex) == '/') {
        /* Line comment: skip to end of line */
        hd_advance(lex); /* consume second '/' */
        while (!hd_is_at_end(lex) && hd_peek(lex) != '\n') {
            hd_advance(lex);
        }
        /* Do NOT consume '\n' — it terminates the comment and will be
         * consumed by hd_skip_whitespace on the next iteration. */
        return;
    }

    if (hd_peek(lex) == '*') {
        /* Block comment: skip to closing '*' '/' */
        hd_advance(lex); /* consume '*' */
        while (!hd_is_at_end(lex)) {
            if (hd_advance(lex) == '*') {
                if (!hd_is_at_end(lex) && hd_peek(lex) == '/') {
                    hd_advance(lex); /* consume '/' */
                    return;
                }
            }
            /* If we hit EOF inside a block comment, just stop.
             * A real compiler would warn about unterminated comment. */
        }
        return;
    }

    /* Not a comment — '/' was a division operator. Don't consume. */
}

static HDTokenType hd_scan_number(HDLexer *lex) {
    char buf[HD_MAX_TOKEN_LEN];
    int i = 0;
    bool is_hex = false;
    bool is_bin = false;
    bool is_float = false;

    if (hd_peek(lex) == '0') {
        hd_advance(lex);
        char c = hd_peek(lex);
        if (c == 'x' || c == 'X') {
            is_hex = true;
            hd_advance(lex);
        } else if (c == 'b' || c == 'B') {
            is_bin = true;
            hd_advance(lex);
        }
    }

    while (!hd_is_at_end(lex) && i < HD_MAX_TOKEN_LEN - 1) {
        char c = hd_peek(lex);
        /* C14 digit separator: ' between digits is ignored (1'000'000).
         * Only skip it when a digit follows, so it never swallows a char
         * literal quote or a trailing separator. */
        if (c == '\'' && i > 0) {
            char nx = lex->src[lex->pos + 1];  /* char after the quote */
            bool sep = is_hex ? isxdigit((unsigned char)nx)
                    : is_bin ? (nx == '0' || nx == '1')
                             : isdigit((unsigned char)nx);
            if (sep) { hd_advance(lex); continue; }
        }
        if (is_hex && isxdigit((unsigned char)c)) {
            buf[i++] = hd_advance(lex);
        } else if (is_bin && (c == '0' || c == '1')) {
            buf[i++] = hd_advance(lex);
        } else if (!is_hex && !is_bin && isdigit((unsigned char)c)) {
            buf[i++] = hd_advance(lex);
        } else if (!is_hex && !is_bin && c == '.' && !is_float
                   && lex->src[lex->pos + 1] != '.') {
            /* Decimal point -> floating point literal. Two dots in a row are
             * NOT a fraction: `case 0...7:` is the HolyC range case, and eating
             * the first dot as `0.` left the parser staring at `..7` and
             * hanging in recovery (3 of TempleOS's 475 .HC files). */
            is_float = true;
            buf[i++] = hd_advance(lex);
            /* Accept trailing digits after the dot */
            while (!hd_is_at_end(lex) && i < HD_MAX_TOKEN_LEN - 1
                   && isdigit((unsigned char)hd_peek(lex))) {
                buf[i++] = hd_advance(lex);
            }
        } else {
            break;
        }
    }
    buf[i] = '\0';

    if (is_float) {
        /* Skip optional exponent: e.g. 1.5e10, 2.0E-3 */
        if (!hd_is_at_end(lex)) {
            char c = hd_peek(lex);
            if (c == 'e' || c == 'E') {
                buf[i++] = hd_advance(lex);
                if (!hd_is_at_end(lex) && (hd_peek(lex) == '+' || hd_peek(lex) == '-')) {
                    buf[i++] = hd_advance(lex);
                }
                while (!hd_is_at_end(lex) && i < HD_MAX_TOKEN_LEN - 1
                       && isdigit((unsigned char)hd_peek(lex))) {
                    buf[i++] = hd_advance(lex);
                }
                buf[i] = '\0';
            }
        }
        /* Skip float suffixes: f, F, l, L (e.g. 1.5f, 2.0L)
         * Also skip decimal float suffixes: df, dd, dl, DF, DD, DL
         * (e.g., 0.0dl, 4.2dd, 1.5df) */
        while (!hd_is_at_end(lex)) {
            char c = hd_peek(lex);
            if (c == 'f' || c == 'F' || c == 'l' || c == 'L') {
                hd_advance(lex);
            } else if (c == 'd' || c == 'D') {
                /* Check for df/dd/dl suffix */
                char next = lex->src[lex->pos + 1];
                if (next == 'f' || next == 'F' || next == 'd' || next == 'D' || next == 'l' || next == 'L') {
                    hd_advance(lex); /* d */
                    hd_advance(lex); /* f/d/l */
                } else {
                    break;
                }
            } else {
                break;
            }
        }
        lex->tok.float_val = strtod(buf, NULL);
        return hd_make_token(lex, HD_TOK_FLOAT);
    }

    /* Check for exponent without decimal point: 4e12, 1E-3, etc.
     * In C, an integer with an exponent is a floating-point literal. */
    if (!hd_is_at_end(lex)) {
        char c = hd_peek(lex);
        if (c == 'e' || c == 'E') {
            buf[i++] = hd_advance(lex);
            if (!hd_is_at_end(lex) && (hd_peek(lex) == '+' || hd_peek(lex) == '-')) {
                buf[i++] = hd_advance(lex);
            }
            while (!hd_is_at_end(lex) && i < HD_MAX_TOKEN_LEN - 1
                   && isdigit((unsigned char)hd_peek(lex))) {
                buf[i++] = hd_advance(lex);
            }
            buf[i] = '\0';
            lex->tok.float_val = strtod(buf, NULL);
            return hd_make_token(lex, HD_TOK_FLOAT);
        }
    }

    if (is_hex) {
        /* Scan suffix to detect unsigned and long/long-long */
        int is_unsigned = 0, nl = 0;
        while (!hd_is_at_end(lex)) {
            char c = hd_peek(lex);
            if (c == 'L' || c == 'l') { nl++; hd_advance(lex); }
            else if (c == 'U' || c == 'u') { is_unsigned = 1; hd_advance(lex); }
            else break;
        }
        lex->tok.is_unsigned = is_unsigned;
        lex->tok.is_long = nl >= 1;
        lex->tok.is_long_long = nl >= 2;
        /* Use strtoull always: strtoll saturates at LLONG_MAX for hex values
         * with bit 63 set (e.g. 0x8000000000000000LL -> 0x7FFFFFFFFFFFFFFF),
         * corrupting the bit pattern. strtoull parses the full 64 bits; the
         * cast to int64_t reinterprets them (two's complement), which is the
         * correct signed value for a bit pattern with the high bit set. */
        lex->tok.int_val = (int64_t)strtoull(buf, NULL, 16);
    } else if (is_bin) {
        int is_unsigned = 0, nl = 0;
        while (!hd_is_at_end(lex)) {
            char c = hd_peek(lex);
            if (c == 'L' || c == 'l') { nl++; hd_advance(lex); }
            else if (c == 'U' || c == 'u') { is_unsigned = 1; hd_advance(lex); }
            else break;
        }
        lex->tok.is_unsigned = is_unsigned;
        lex->tok.is_long = nl >= 1;
        lex->tok.is_long_long = nl >= 2;
        lex->tok.int_val = (int64_t)strtoull(buf, NULL, 2);
    } else {
        /* Scan suffix to detect unsigned and long/long-long */
        int is_unsigned = 0, nl = 0;
        while (!hd_is_at_end(lex)) {
            char c = hd_peek(lex);
            if (c == 'L' || c == 'l') { nl++; hd_advance(lex); }
            else if (c == 'U' || c == 'u') { is_unsigned = 1; hd_advance(lex); }
            else break;
        }
        /* Check for exponent without decimal point: 1E0, 2e+3, 5E-2 */
        if (!hd_is_at_end(lex)) {
            char c = hd_peek(lex);
            if (c == 'e' || c == 'E') {
                /* Consume exponent */
                buf[i++] = hd_advance(lex);
                if (!hd_is_at_end(lex) && (hd_peek(lex) == '+' || hd_peek(lex) == '-')) {
                    buf[i++] = hd_advance(lex);
                }
                while (!hd_is_at_end(lex) && i < HD_MAX_TOKEN_LEN - 1
                       && isdigit((unsigned char)hd_peek(lex))) {
                    buf[i++] = hd_advance(lex);
                }
                buf[i] = '\0';
                /* Skip float suffixes */
                while (!hd_is_at_end(lex)) {
                    c = hd_peek(lex);
                    if (c == 'f' || c == 'F' || c == 'l' || c == 'L') {
                        hd_advance(lex);
                    } else if (c == 'd' || c == 'D') {
                        char next = lex->src[lex->pos + 1];
                        if (next == 'f' || next == 'F' || next == 'd' || next == 'D' || next == 'l' || next == 'L') {
                            hd_advance(lex);
                            hd_advance(lex);
                        } else break;
                    } else break;
                }
                lex->tok.float_val = strtod(buf, NULL);
                return hd_make_token(lex, HD_TOK_FLOAT);
            }
        }
        lex->tok.is_unsigned = is_unsigned;
        lex->tok.is_long = nl >= 1;
        lex->tok.is_long_long = nl >= 2;
        lex->tok.int_val = is_unsigned ? (int64_t)strtoull(buf, NULL, 10) : strtoll(buf, NULL, 10);
    }
    return hd_make_token(lex, HD_TOK_INT);
}

static HDTokenType hd_scan_string(HDLexer *lex) {
    /* The opening quote was already consumed by hd_lex_next (it advanced past
     * the first char and dispatched to this scanner). lex->tok.text[0] holds it. */
    char quote = lex->tok.text[0];
    int i = 0;
    while (!hd_is_at_end(lex) && i < HD_MAX_STRING_LEN - 1) {
        char c = hd_peek(lex);
        if (c == quote) {
            hd_advance(lex);
            break;
        }
        if (c == '\\') {
            hd_advance(lex);
            char esc = hd_peek(lex);
            switch (esc) {
                case 'n': lex->tok.str_val[i++] = '\n'; break;
                case 't': lex->tok.str_val[i++] = '\t'; break;
                case 'r': lex->tok.str_val[i++] = '\r'; break;
                case '\\': lex->tok.str_val[i++] = '\\'; break;
                case '"': lex->tok.str_val[i++] = '"'; break;
                case '\'': lex->tok.str_val[i++] = '\''; break;
                case '0': lex->tok.str_val[i++] = '\0'; break;
                case 'a': lex->tok.str_val[i++] = '\a'; break;  /* BEL (7) */
                case 'b': lex->tok.str_val[i++] = '\b'; break;  /* BS (8) */
                case 'f': lex->tok.str_val[i++] = '\f'; break;  /* FF (12) */
                case 'v': lex->tok.str_val[i++] = '\v'; break;  /* VT (11) */
                case '?': lex->tok.str_val[i++] = '?'; break;  /* \? = ? */
                default: lex->tok.str_val[i++] = esc; break;    /* unknown: raw char */
            }
            hd_advance(lex);
        } else {
            lex->tok.str_val[i++] = hd_advance(lex);
        }
    }
    lex->tok.str_val[i] = '\0';
    /* Set int_val for char tokens so array dimensions and other contexts
     * that read tok.int_val get the correct character value */
    if (quote != '"') {
        lex->tok.int_val = (int64_t)(unsigned char)lex->tok.str_val[0];
    }
    return hd_make_token(lex, quote == '"' ? HD_TOK_STRING : HD_TOK_CHAR);
}

static HDTokenType hd_scan_identifier(HDLexer *lex) {
    char buf[HD_MAX_TOKEN_LEN];
    int i = 0;
    while (!hd_is_at_end(lex) && i < HD_MAX_TOKEN_LEN - 1) {
        char c = hd_peek(lex);
        if (isalnum((unsigned char)c) || c == '_') {
            buf[i++] = hd_advance(lex);
        } else {
            break;
        }
    }
    buf[i] = '\0';
    return hd_make_ident_or_keyword(lex, buf);
}

HDTokenType hd_lex_next(HDLexer *lex) {
    if (lex->has_error) return HD_TOK_EOF;

    hd_skip_whitespace(lex);

    if (hd_is_at_end(lex)) {
        return hd_make_token(lex, HD_TOK_EOF);
    }

    lex->tok.line = lex->line;
    lex->tok.col = lex->col;
    lex->tok.text[0] = '\0';

    char c = hd_advance(lex);
    lex->tok.text[0] = c;   /* remember the leading char (used by string/char scanner) */
    lex->tok.text[1] = '\0';  /* terminate: single-char tokens must not inherit the previous token's text[1..] */

    /* Wide string/char literal prefix: L"..." / L'...' (also u/U/u8). The
     * prefix char is followed immediately by a quote — consume it and scan
     * the literal as a normal string/char (we treat wide as narrow; the
     * VALUE is the same for ASCII). Without this, L lexes as an identifier
     * and the quote becomes a separate token. */
    if ((c == 'L' || c == 'u' || c == 'U') &&
        !hd_is_at_end(lex) && (hd_peek(lex) == '"' || hd_peek(lex) == '\'')) {
        c = hd_advance(lex);   /* consume the prefix, c is now the quote */
        lex->tok.text[0] = c;
        lex->tok.text[1] = '\0';
    }

    switch (c) {
        /* Single-char tokens */
        case '(': return hd_make_token(lex, HD_TOK_LPAREN);
        case ')': return hd_make_token(lex, HD_TOK_RPAREN);
        case '{': return hd_make_token(lex, HD_TOK_LBRACE);
        case '}': return hd_make_token(lex, HD_TOK_RBRACE);
        case '[': return hd_make_token(lex, HD_TOK_LBRACKET);
        case ']': return hd_make_token(lex, HD_TOK_RBRACKET);
        case ',': return hd_make_token(lex, HD_TOK_COMMA);
        case ';': return hd_make_token(lex, HD_TOK_SEMI);
        case ':': return hd_make_token(lex, HD_TOK_COLON);
        case '?': return hd_make_token(lex, HD_TOK_QUESTION);
        case '.': {
            /* Check for ... (ellipsis) */
            if (lex->src[lex->pos] == '.' && lex->src[lex->pos + 1] == '.') {
                lex->pos += 2;
                return hd_make_token(lex, HD_TOK_ELLIPSIS);
            }
            /* Check for .digit (float literal starting with dot, e.g. .5, .01e2) */
            if (isdigit((unsigned char)lex->src[lex->pos])) {
                /* Parse as float: .digits[.digits][e|E[+-]digits] */
                char buf[HD_MAX_TOKEN_LEN];
                int i = 0;
                buf[i++] = '.';  /* the dot was already consumed */
                /* Consume digits after the dot */
                while (!hd_is_at_end(lex) && i < HD_MAX_TOKEN_LEN - 1
                       && isdigit((unsigned char)hd_peek(lex))) {
                    buf[i++] = hd_advance(lex);
                }
                /* Skip optional exponent */
                if (!hd_is_at_end(lex) && (hd_peek(lex) == 'e' || hd_peek(lex) == 'E')) {
                    buf[i++] = hd_advance(lex);
                    if (!hd_is_at_end(lex) && (hd_peek(lex) == '+' || hd_peek(lex) == '-')) {
                        buf[i++] = hd_advance(lex);
                    }
                    while (!hd_is_at_end(lex) && i < HD_MAX_TOKEN_LEN - 1
                           && isdigit((unsigned char)hd_peek(lex))) {
                        buf[i++] = hd_advance(lex);
                    }
                }
                /* Skip float suffixes */
                while (!hd_is_at_end(lex)) {
                    char c = hd_peek(lex);
                    if (c == 'f' || c == 'F' || c == 'l' || c == 'L') {
                        hd_advance(lex);
                    } else break;
                }
                buf[i] = '\0';
                lex->tok.float_val = strtod(buf, NULL);
                return hd_make_token(lex, HD_TOK_FLOAT);
            }
            return hd_make_token(lex, HD_TOK_DOT);
        }
        case '~': return hd_make_token(lex, HD_TOK_TILDE);

        /* Multi-char operators */
        case '+':
            if (hd_peek(lex) == '+') { hd_advance(lex); return hd_make_token(lex, HD_TOK_PLUS_PLUS); }
            if (hd_peek(lex) == '=') { hd_advance(lex); return hd_make_token(lex, HD_TOK_PLUS_ASSIGN); }
            return hd_make_token(lex, HD_TOK_PLUS);
        case '-':
            if (hd_peek(lex) == '-') { hd_advance(lex); return hd_make_token(lex, HD_TOK_MINUS_MINUS); }
            if (hd_peek(lex) == '=') { hd_advance(lex); return hd_make_token(lex, HD_TOK_MINUS_ASSIGN); }
            if (hd_peek(lex) == '>') { hd_advance(lex); return hd_make_token(lex, HD_TOK_ARROW); }
            return hd_make_token(lex, HD_TOK_MINUS);
        case '*':
            if (hd_peek(lex) == '=') { hd_advance(lex); return hd_make_token(lex, HD_TOK_STAR_ASSIGN); }
            return hd_make_token(lex, HD_TOK_STAR);
        case '/':
            if (hd_peek(lex) == '/' || hd_peek(lex) == '*') {
                hd_skip_comment(lex);
                return hd_lex_next(lex);
            }
            if (hd_peek(lex) == '=') { hd_advance(lex); return hd_make_token(lex, HD_TOK_SLASH_ASSIGN); }
            return hd_make_token(lex, HD_TOK_SLASH);
        case '%':
            if (hd_peek(lex) == '=') { hd_advance(lex); return hd_make_token(lex, HD_TOK_PERCENT_ASSIGN); }
            return hd_make_token(lex, HD_TOK_PERCENT);
        case '&':
            if (hd_peek(lex) == '&') { hd_advance(lex); return hd_make_token(lex, HD_TOK_AND); }
            if (hd_peek(lex) == '=') { hd_advance(lex); return hd_make_token(lex, HD_TOK_AMP_ASSIGN); }
            return hd_make_token(lex, HD_TOK_AMP);
        case '|':
            if (hd_peek(lex) == '|') { hd_advance(lex); return hd_make_token(lex, HD_TOK_OR); }
            if (hd_peek(lex) == '=') { hd_advance(lex); return hd_make_token(lex, HD_TOK_PIPE_ASSIGN); }
            return hd_make_token(lex, HD_TOK_PIPE);
        case '^':
            if (hd_peek(lex) == '^') { hd_advance(lex); return hd_make_token(lex, HD_TOK_LXOR); }
            if (hd_peek(lex) == '=') { hd_advance(lex); return hd_make_token(lex, HD_TOK_CARET_ASSIGN); }
            return hd_make_token(lex, HD_TOK_CARET);
        case '`': return hd_make_token(lex, HD_TOK_BACKTICK);
        case '!':
            if (hd_peek(lex) == '=') { hd_advance(lex); return hd_make_token(lex, HD_TOK_NE); }
            return hd_make_token(lex, HD_TOK_BANG);
        case '=':
            if (hd_peek(lex) == '=') { hd_advance(lex); return hd_make_token(lex, HD_TOK_EQ); }
            return hd_make_token(lex, HD_TOK_ASSIGN);
        case '<':
            if (hd_peek(lex) == '<') { hd_advance(lex); if (hd_peek(lex) == '=') { hd_advance(lex); return hd_make_token(lex, HD_TOK_SHL_ASSIGN); } return hd_make_token(lex, HD_TOK_SHL); }
            if (hd_peek(lex) == '=') { hd_advance(lex); return hd_make_token(lex, HD_TOK_LE); }
            return hd_make_token(lex, HD_TOK_LT);
        case '>':
            if (hd_peek(lex) == '>') { hd_advance(lex); if (hd_peek(lex) == '=') { hd_advance(lex); return hd_make_token(lex, HD_TOK_SHR_ASSIGN); } return hd_make_token(lex, HD_TOK_SHR); }
            if (hd_peek(lex) == '=') { hd_advance(lex); return hd_make_token(lex, HD_TOK_GE); }
            return hd_make_token(lex, HD_TOK_GT);

        /* Literals */
        case '"':
        case '\'':
            return hd_scan_string(lex);

        default:
            if (isdigit((unsigned char)c)) {
                lex->pos--; /* step back */
                lex->col--;
                return hd_scan_number(lex);
            }
            if (isalpha((unsigned char)c) || c == '_') {
                lex->pos--; /* step back */
                lex->col--;
                return hd_scan_identifier(lex);
            }
            hd_lex_error(lex, "Unexpected character: '%c'", c);
            return HD_TOK_EOF;
    }
}

HDTokenType hd_lex_peek(HDLexer *lex) {
    return lex->tok.type;
}

int hd_lex_expect(HDLexer *lex, HDTokenType expected) {
    if (lex->tok.type != expected) {
        hd_lex_error(lex, "Expected token %d, got %d", expected, lex->tok.type);
        return -1;
    }
    return 0;
}

int hd_int_width(const HDToken *t) {
    if (!t) return 0;
    /* SysV x86-64: long is 64 bits. LL is always at least 64 in C11. */
    return (t->is_long_long || t->is_long) ? 64 : 32;
}
