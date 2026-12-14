;;; merkurius-mode.el --- Major mode for Mercury and Merkurius -*- lexical-binding: t -*-

;; Part of the LLVM Project, under the Apache License v2.0 with LLVM
;; Exceptions. See https://llvm.org/LICENSE.txt for license information.
;; SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

;;; Commentary:

;; Indentation and highlighting for Mercury, with Merkurius' extensions:
;; receive goals with select arms, do loops, process declarations and
;; OpenMP directives. Indentation uses SMIE with Mercury's operators.
;;
;; To use it, add to ~/.emacs:
;;
;;   (add-to-list 'load-path "~/git/merkurius/llvm-project/merkurius/utils/emacs")
;;   (require 'merkurius-mode)
;;
;; which also opens .m files in it. The layout, with an offset of 2:
;;
;;   main(!IO) :-
;;     ( if palindrome(L) then
;;       io.write_string("yes\n", !IO)
;;     else
;;       io.write_string("no\n", !IO)
;;     ),
;;     receive [io(!IO)] (
;;       select(Self, ping(Pinger)) ->
;;         send(Pinger, pong, !IO)
;;     ;
;;       select(Self, finished) ->
;;         true
;;     ).
;;
;; A goal's body is one offset in from its `(', so that with 2 it lines up
;; after `( '; `else', `;' and `)' go back to the `(' column; a `->' or
;; `do' arm's body is one offset further than its first line. A call's
;; arguments that go on to another line are one offset in from the line
;; of the call. With an offset of 4 this is the layout of Mercury's
;; library.
;;
;; In a type declaration, `--->' on a line of its own is one offset in,
;; and a `;' lines up under the `--->'. C-c C-t (`merkurius-format-type')
;; lays out the declaration at point with one constructor a line:
;;
;;   :- type ping_msg
;;     ---> ping(mailbox(pong_msg))
;;     ;    finished.

;;; Code:

(require 'smie)
(require 'subr-x)

(defgroup merkurius nil
  "Mercury and Merkurius source code."
  :group 'languages
  :prefix "merkurius-")

(defcustom merkurius-indent-offset 2
  "Columns a body is indented by."
  :type 'integer
  :safe #'integerp)

;;;; Syntax

(defvar merkurius-mode-syntax-table
  (let ((table (make-syntax-table)))
    (modify-syntax-entry ?_ "w" table)
    (modify-syntax-entry ?% "<" table)
    (modify-syntax-entry ?\n ">" table)
    ;; Layout characters, as the reference manual lists them.
    (modify-syntax-entry ?\v " " table)
    (modify-syntax-entry ?\f " " table)
    (modify-syntax-entry ?/ ". 14" table)
    (modify-syntax-entry ?* ". 23" table)
    (modify-syntax-entry ?\" "\"" table)
    (modify-syntax-entry ?' "\"" table)
    (modify-syntax-entry ?\\ "\\" table)
    (dolist (c '(?+ ?- ?= ?< ?> ?: ?! ?& ?| ?^ ?~ ?? ?@ ?# ?$ ?. ?, ?\;))
      (modify-syntax-entry c "." table))
    table)
  "Syntax table of `merkurius-mode'.")

(defconst merkurius--syntax-propertize
  (syntax-propertize-rules
   ;; 0'c is a character code, whose quote opens no name; in '0' the
   ;; quote after the 0 closes one.
   ("\\(?:^\\|[^'[:alnum:]_]\\)0\\('\\)" (1 "."))
   ;; A numeric escape ends with a backslash, '\x1f\' or '\37\', which
   ;; escapes nothing.
   ("\\\\\\(?:x[0-9a-fA-F]+\\|[0-7]+\\)\\(\\\\\\)" (1 "."))
   ;; A dot between word characters joins a qualified name, io.write, or
   ;; a float, 1.5; only a dot before a layout character, a comment or
   ;; the end ends a clause.
   ("\\w\\(\\.\\)\\w" (1 "_")))
  "Syntax properties that the syntax table cannot give.")

;;;; Highlighting

(defconst merkurius--declarations
  '("module" "end_module" "interface" "implementation" "import_module"
    "use_module" "include_module" "pred" "func" "mode" "inst" "type"
    "solver" "typeclass" "instance" "pragma" "promise" "initialise"
    "initialize" "finalise" "finalize" "mutable" "process" "external")
  "Words that start a declaration after `:-'.")

(defconst merkurius--keywords
  '("if" "then" "else" "not" "some" "all" "do" "is" "where" "receive"
    "select" "receives" "on" "try" "catch" "catch_any" "promise_pure"
    "promise_semipure" "promise_impure" "promise_equivalent_solutions"
    "require_complete_switch" "require_det" "require_semidet"
    "require_multi" "require_nondet" "require_cc_multi" "require_cc_nondet"
    "require_erroneous" "require_failure" "impure" "semipure" "atomic"
    "or_else" "trace" "arbitrary" "disable_warnings")
  "Words of goals and declarations.")

(defconst merkurius--determinisms
  '("det" "semidet" "multi" "nondet" "cc_multi" "cc_nondet" "erroneous"
    "failure")
  "Determinism categories.")

(defconst merkurius-font-lock-keywords
  `((,(concat "^:-[ \t]*" (regexp-opt merkurius--declarations 'symbols))
     (1 font-lock-preprocessor-face))
    ("^[ \t]*\\(:- *\\)?\\(omp\\|pragma omp\\)\\_>" . font-lock-preprocessor-face)
    (,(regexp-opt merkurius--keywords 'symbols) . font-lock-keyword-face)
    (,(concat "\\_<is[ \t]+" (regexp-opt merkurius--determinisms 'symbols))
     (1 font-lock-type-face))
    ("\\_<\\(true\\|fail\\|false\\)\\_>" . font-lock-constant-face)
    ;; A do loop's iterators.
    (,(concat (regexp-opt '("for" "foreach" "foreacharg" "fromto" "count"
                            "param")
                          'symbols)
              "(")
     (1 font-lock-builtin-face))
    ("\\_<[A-Z_][A-Za-z0-9_]*\\_>" . font-lock-variable-name-face)
    ("^\\([a-z][A-Za-z0-9_]*\\)" (1 font-lock-function-name-face))
    ("\\_<0'\\(\\\\.\\|.\\)" . font-lock-string-face))
  "Highlighting of `merkurius-mode'.")

;;;; Tokens

(defun merkurius--clause-end-p ()
  "Whether the dot at point ends a clause: it is followed by layout, a
comment or the end, and is not the end of an operator such as `..'."
  (and (eq (char-after) ?.)
       (not (memq (char-before) (string-to-list "-+*/\\^<>=~:?@#&$!|.")))
       (let ((next (char-after (1+ (point)))))
         (or (null next) (memq next '(?\s ?\t ?\n ?%))))))

(defun merkurius--declaration-start-p (start)
  "Whether the `:-' at START begins a declaration rather than a body."
  (save-excursion
    (goto-char start)
    (skip-chars-backward " \t\n")
    (or (bobp)
        (progn (backward-char) (merkurius--clause-end-p)))))

(defun merkurius--token-at (start end)
  "The token between START and END, with `:-' told apart."
  (let ((text (buffer-substring-no-properties start end)))
    (if (and (equal text ":-") (merkurius--declaration-start-p start))
        ":-decl"
      text)))

(defun merkurius--forward-token ()
  "Moves over the next token and returns it."
  (forward-comment (point-max))
  (let ((start (point)))
    (cond
     ((merkurius--clause-end-p) (forward-char) ".")
     ((memq (char-after) '(?, ?\;)) (forward-char) (string (char-before)))
     ((looking-at "[-+*/\\\\^<>=~:?@#&$!|.]+")
      (goto-char (match-end 0))
      (merkurius--token-at start (point)))
     (t
      ;; A name, or else any other punctuation, so that no character stops
      ;; SMIE.
      (skip-syntax-forward "w_")
      (when (= (point) start) (skip-syntax-forward "."))
      (buffer-substring-no-properties start (point))))))

(defun merkurius--backward-token ()
  "Moves back over the previous token and returns it."
  (forward-comment (- (point)))
  (let ((end (point)))
    (cond
     ((and (eq (char-before) ?.)
           (save-excursion (backward-char) (merkurius--clause-end-p)))
      (backward-char) ".")
     ((memq (char-before) '(?, ?\;)) (backward-char) (string (char-after)))
     ((memq (char-before) (string-to-list "-+*/\\^<>=~:?@#&$!|."))
      (skip-chars-backward "-+*/\\\\^<>=~:?@#&$!|.")
      (merkurius--token-at (point) end))
     (t
      (skip-syntax-backward "w_")
      (when (= (point) end) (skip-syntax-backward "."))
      (buffer-substring-no-properties (point) end)))))

;;;; Grammar

(defconst merkurius-smie-grammar
  (smie-prec2->grammar
   (smie-bnf->prec2
    '((id)
      (clauses (clause) (clauses "." clauses))
      (clause (goal) (":-decl" goal) (goal ":-" goal) (goal "-->" goal)
              (goal "--->" goal))
      (goal (id) (goal "," goal) (goal ";" goal) (goal "->" goal)
            (goal "do" goal) (goal "&" goal) (goal "=>" goal)
            (goal "<=" goal) (goal "<=>" goal)
            ("if" goal "then" goal "else" goal)))
    '((assoc "."))
    '((assoc ":-" "-->" "--->"))
    '((nonassoc "else") (assoc ";") (assoc "<=>" "=>" "<=") (assoc "->" "do")
      (assoc "," "&"))))
  "Mercury's goal operators, from loosest to tightest binding.")

;;;; Indentation

(defun merkurius--enclosing-paren ()
  "The position of the innermost `(' or `[' around point, or nil."
  (nth 1 (syntax-ppss)))

(defun merkurius--goal-paren-p (pos)
  "Whether the bracket at POS opens a goal, `( ', not a call's arguments."
  (and pos
       (eq (char-after pos) ?\()
       (save-excursion
         (goto-char pos)
         (or (bolp)
             (memq (char-before) '(?\s ?\t ?\( ?\[ ?,))))))

(defun merkurius--hanging-p (pos)
  "Whether the bracket at POS ends its line."
  (save-excursion
    (goto-char (1+ pos))
    (skip-chars-forward " \t")
    (or (eolp) (looking-at "%"))))

(defun merkurius--base-column (pos)
  "The column that the contents of the goal bracket at POS indent from:
its own if it starts its line, or else its line's indentation, as for
`receive [...] (', `promise_pure ( if' and `X = ( if'."
  (save-excursion
    (goto-char pos)
    (if (= (current-column) (current-indentation))
        (current-column)
      (current-indentation))))

(defun merkurius--paren-column (&optional if-part)
  "The base column of the goal bracket around point, or nil. With IF-PART,
for `then' and `else' and their goals: in a bracket that ends its line
and has an `if' first on the next, as after `promise_pure (', that
`if''s column."
  (let ((pos (merkurius--enclosing-paren)))
    (and (merkurius--goal-paren-p pos)
         (or (and if-part
                  (merkurius--hanging-p pos)
                  (save-excursion
                    (goto-char (1+ pos))
                    (forward-comment (point-max))
                    (and (looking-at "if\\_>") (current-column))))
             (merkurius--base-column pos)))))

(defun merkurius--arm-start-column (token-pos)
  "The indentation of the line where the goal before TOKEN-POS starts:
the arm's condition of a `->' or a loop's iterators before `do'."
  (save-excursion
    (goto-char token-pos)
    (let ((paren (merkurius--enclosing-paren))
          (column nil))
      ;; Back over the goals before the token, up to a `;', `(' or `:-'.
      (while (let ((before (point))
                   (token (merkurius--backward-token)))
               (cond
                ((or (bobp) (member token '(";" ":-" ":-decl" "." "then"
                                            "else" "->" "do" "catch"
                                            "catch_any")))
                 (goto-char before)
                 nil)
                ((equal token "")
                 (if (and paren (<= (1- (point)) paren))
                     (progn (goto-char before) nil)
                   (condition-case nil
                       (progn (backward-sexp) t)
                     (scan-error (goto-char before) nil))))
                (t t))))
      (forward-comment (point-max))
      (setq column (if (and paren (merkurius--goal-paren-p paren)
                            (= (line-number-at-pos)
                               (line-number-at-pos paren))
                            (not (merkurius--hanging-p paren)))
                       (+ (merkurius--base-column paren) 0)
                     (current-indentation)))
      column)))

(defun merkurius--conjunct-column (comma)
  "The column where the first of the goals conjoined by the `,' at COMMA
starts, which all of them align with."
  (save-excursion
    (goto-char comma)
    (while (progn (smie-backward-sexp ",")
                  (let ((after (point)))
                    (if (equal (merkurius--backward-token) ",")
                        t
                      (goto-char after)
                      nil))))
    (forward-comment (point-max))
    (let ((first (point))
          (pos (merkurius--enclosing-paren)))
      ;; After `( ' or `; ' on the same line, the goals after the first
      ;; go one offset in from the bracket, as in Mercury's library.
      (if (and (merkurius--goal-paren-p pos)
               (save-excursion
                 (member (merkurius--backward-token) '("" ";")))
               (save-excursion
                 (merkurius--backward-token)
                 (= (line-number-at-pos) (line-number-at-pos first)))
               (save-excursion
                 (let ((token (merkurius--backward-token)))
                   ;; An empty token: the `(' is right before.
                   (or (equal token ";") (= (point) (1+ pos))))))
          (+ (merkurius--base-column pos) merkurius-indent-offset)
        (current-column)))))

(defun merkurius-smie-rules (kind token)
  "Indentation rules of `merkurius-mode', for SMIE's KIND and TOKEN."
  (let ((offset merkurius-indent-offset))
    (pcase (cons kind token)
      (`(:elem . basic) offset)
      (`(:elem . args) 0)
      (`(:list-intro . ,(or ":-" ":-decl" "-->")) t)
      ;; A clause's body, one offset in from its head; a lambda's, one
      ;; offset in from the line of its `:-'.
      (`(:after . ,(or ":-" "-->"))
       `(column . ,(if (merkurius--enclosing-paren)
                       (+ (current-indentation) offset)
                     offset)))
      (`(:after . ":-decl") `(column . ,offset))
      ;; A type's constructors.
      (`(:before . "--->") `(column . ,offset))
      ;; `else' and `;' go back to the goal bracket's column; a type's `;'
      ;; aligns with its `--->'.
      (`(:before . ,(or "else" ";"))
       (let ((column (merkurius--paren-column (equal token "else"))))
         (cond
          (column `(column . ,column))
          ((and (equal token ";") (smie-rule-parent-p "--->"))
           (smie-rule-parent))
          ((equal token ";") `(column . ,offset)))))
      ;; The goals of `then', `else' and `;': one offset in from the
      ;; bracket.
      (`(:after . ,(or "then" "else" ";"))
       (let ((column (merkurius--paren-column (not (equal token ";")))))
         (cond
          (column `(column . ,(+ column offset)))
          ((equal token ";") `(column . ,(* 2 offset))))))
      ;; An arm's or loop's body: one offset further than its first line.
      (`(:after . ,(or "->" "do"))
       `(column . ,(+ (merkurius--arm-start-column (point)) offset)))
      ;; A conjoined goal aligns with the goal before it.
      (`(:after . ",") `(column . ,(merkurius--conjunct-column (point))))
      ;; `then' on a line of its own goes back to the bracket, and a
      ;; condition on the lines after `( if' is one offset in.
      (`(:before . "then")
       (let ((column (merkurius--paren-column t)))
         (and column `(column . ,column))))
      (`(:after . "if")
       (let ((column (merkurius--paren-column)))
         (and column `(column . ,(+ column offset)))))
)))

(defun merkurius--name-column (pos)
  "The column of the name whose arguments the bracket at POS opens, or the
indentation of its line if no name is right before it, as after `where'."
  (save-excursion
    (goto-char pos)
    (if (memq (char-syntax (or (char-before) ?\s)) '(?w ?_))
        (progn (skip-syntax-backward "w_") (current-column))
      (current-indentation))))

(defun merkurius--try-paren-p (pos)
  "Whether the bracket at POS opens a try goal."
  (save-excursion
    (goto-char (1+ pos))
    (forward-comment (point-max))
    (looking-at "try\\_>")))

(defun merkurius--indent-try ()
  "The `(' column for a try goal's `then', `else', `catch' and
`catch_any'."
  (save-excursion
    (back-to-indentation)
    (let ((pos (merkurius--enclosing-paren)))
      (and (looking-at "\\(then\\|else\\|catch\\|catch_any\\)\\_>")
           (merkurius--goal-paren-p pos)
           (merkurius--try-paren-p pos)
           (merkurius--base-column pos)))))

(defun merkurius--indent-in-call ()
  "The indentation of a line inside a call's or term's brackets, or of a
closing bracket: one offset in from the line of the call, or for a
closer, the column of what it closes."
  (save-excursion
    (back-to-indentation)
    (let* ((closer (looking-at "[])]"))
           (pos (merkurius--enclosing-paren)))
      (cond
       ((or (null pos) (looking-at "%\\|/\\*")) nil)
       (closer
        (save-excursion
          (goto-char pos)
          (cond
           ((merkurius--goal-paren-p pos) (merkurius--base-column pos))
           ((not (merkurius--hanging-p pos)) (current-column))
           (t (merkurius--name-column pos)))))
       ((merkurius--goal-paren-p pos)
        ;; The first goal in a bracket: one offset in from it.
        (let ((first (save-excursion
                       (goto-char (1+ pos))
                       (forward-comment (point-max))
                       (point))))
          (when (>= first (point))
            (+ (merkurius--base-column pos) merkurius-indent-offset))))
       ((merkurius--hanging-p pos)
        (+ (merkurius--name-column pos) merkurius-indent-offset))
       ((memq (char-after pos) '(?\[ ?\{))
        ;; A list's or tuple's elements after the first align with it.
        (save-excursion
          (goto-char (1+ pos))
          (skip-chars-forward " \t")
          (current-column)))
       (t
        ;; A call's arguments after the first go one offset in from the
        ;; line of the call.
        (save-excursion
          (goto-char pos)
          (+ (current-indentation) merkurius-indent-offset)))))))

(defun merkurius--clause-start-indent ()
  "Column 0 for a line that starts a clause or declaration."
  (save-excursion
    (back-to-indentation)
    (let ((here (point)))
      (and (null (merkurius--enclosing-paren))
           (progn (forward-comment (- (point)))
                  (or (bobp)
                      (and (eq (char-before) ?.)
                           (progn (backward-char)
                                  (merkurius--clause-end-p)))))
           (goto-char here)
           0))))

(defun merkurius--indent-fixed ()
  "The indentation of a line that starts inside a string, or starts one
that goes on past it, as foreign code does: it keeps its own."
  (save-excursion
    (back-to-indentation)
    (when (or (nth 3 (syntax-ppss (line-beginning-position)))
              (and (eq (char-after) ?\")
                   (nth 3 (syntax-ppss (line-end-position)))))
      (current-indentation))))

(defun merkurius--clause-start ()
  "The start of the clause or declaration that point is in."
  (save-excursion
    (let ((found nil))
      (while (and (not found) (re-search-backward "\\.[ \t]*\\(%.*\\)?$" nil t))
        (let ((ppss (syntax-ppss)))
          (when (and (not (nth 3 ppss)) (not (nth 4 ppss))
                     (merkurius--clause-end-p))
            (forward-char)
            (setq found t))))
      (unless found (goto-char (point-min)))
      (forward-comment (point-max))
      (point))))

(defun merkurius--indent-declaration ()
  "One offset for a line that goes on with a declaration, out of brackets:
`is det', `receives', `where' and the like. A type's `--->' and `;' are
left to SMIE."
  (save-excursion
    (back-to-indentation)
    (let ((here (point)))
      (and (not (looking-at "%\\|--->\\|;"))
           (null (merkurius--enclosing-paren))
           (let ((start (merkurius--clause-start)))
             (and (< start here)
                  (save-excursion (goto-char start) (looking-at ":-"))
                  (or (looking-at "where\\_>")
                      (not (save-excursion
                             (goto-char start)
                             (re-search-forward "--->" here t))))))
           merkurius-indent-offset))))

(defun merkurius--indent-function-body ()
  "One offset for the body of a function clause whose head's line ends
with `='."
  (save-excursion
    (back-to-indentation)
    (and (null (merkurius--enclosing-paren))
         (not (looking-at "%"))
         (progn (forward-comment (- (point)))
                (eq (char-before) ?=))
         (not (memq (char-before (1- (point))) '(?= ?< ?> ?\\ ?: ?@)))
         (progn (backward-char)
                (= (merkurius--clause-start)
                   (progn (beginning-of-line) (point))))
         (= (current-indentation) 0)
         merkurius-indent-offset)))

(defun merkurius--indent-doc-comment ()
  "One offset for a comment between clauses that documents the declaration
or clause after it, as Mercury's library writes them, unless it is in
column 0; 0 for other comments between clauses, such as rules of dashes
and those before a module's sections and imports."
  (save-excursion
    (back-to-indentation)
    (when (and (looking-at "%") (null (merkurius--enclosing-paren))
               (save-excursion
                 (forward-comment (- (point)))
                 (or (bobp)
                     (and (eq (char-before) ?.)
                          (progn (backward-char) (merkurius--clause-end-p))))))
      (if (and (not (looking-at "%[-=%]\\{4,\\}"))
               (> (current-indentation) 0)
               (save-excursion
                 (forward-comment (point-max))
                 (not (looking-at
                       (concat ":-[ \t]*"
                               (regexp-opt '("module" "interface"
                                             "implementation" "end_module"
                                             "import_module" "use_module"
                                             "include_module")
                                           'symbols))))))
          merkurius-indent-offset
        0))))

(defconst merkurius--goal-operators
  '("," ";" "." ":-" ":-decl" "-->" "--->" "->" "=>" "<=" "<=>" "&" "do"
    "then" "else" "if")
  "Tokens that end a goal rather than leave an expression unfinished.")

(defun merkurius--ends-in-operator-p ()
  "Whether the code before point, skipping comments, ends with an
operator that leaves an expression unfinished, such as `++'."
  (save-excursion
    (forward-comment (- (point)))
    (and (memq (char-before) (string-to-list "-+*/\\^<>=~@#$|"))
         (not (member (merkurius--backward-token) merkurius--goal-operators)))))

(defun merkurius--indent-continuation ()
  "One offset in from the line where an expression starts, for a line
after one that ends with an operator such as `++'."
  (save-excursion
    (back-to-indentation)
    (let ((pos (merkurius--enclosing-paren)))
      (when (and (not (looking-at "%"))
                 (or (null pos) (merkurius--goal-paren-p pos))
                 (merkurius--ends-in-operator-p))
        (merkurius--expression-start)
        (+ (current-indentation) merkurius-indent-offset)))))

(defun merkurius--expression-start ()
  "Moves back to the start of the expression that point is in: past
names, operators and bracketed terms, to just after a goal's operator or
an opening bracket."
  (let ((done nil))
    (while (not done)
      (let ((before (point))
            (token (merkurius--backward-token)))
        (cond
         ((bobp) (setq done t))
         ((member token merkurius--goal-operators)
          (goto-char before) (setq done t))
         ((equal token "")
          (if (memq (char-syntax (char-before)) '(?\) ?\"))
              (condition-case nil
                  (backward-sexp)
                (scan-error (goto-char before) (setq done t)))
            (goto-char before) (setq done t))))))
    (forward-comment (point-max))))

(defun merkurius--indent-try-goal ()
  "One offset in from a try goal's bracket for its goal on the line after
`( try [...]'."
  (save-excursion
    (back-to-indentation)
    (let ((pos (merkurius--enclosing-paren)))
      (and (not (looking-at "\\(then\\|else\\|catch\\|catch_any\\|%\\)\\_>"))
           (merkurius--goal-paren-p pos)
           (merkurius--try-paren-p pos)
           (progn (forward-comment (- (point)))
                  (= (line-number-at-pos) (line-number-at-pos pos)))
           (+ (merkurius--base-column pos) merkurius-indent-offset)))))

;;;; Type declarations

(defun merkurius--type-declaration ()
  "The start of the type declaration that point is in, out of brackets,
or nil."
  (save-excursion
    (let ((start (merkurius--clause-start)))
      (and (null (merkurius--enclosing-paren))
           (progn (goto-char start)
                  (looking-at ":-[ \t]*\\(solver[ \t]+\\)?type\\_>"))
           start))))

(defun merkurius--type-separators (start end)
  "The positions of the `--->', `;' and `where' between START and END that
are out of brackets, strings and comments, in order, each as (TEXT . POS)."
  (save-excursion
    (goto-char start)
    (let ((depth (nth 0 (syntax-ppss start)))
          (found nil))
      (while (re-search-forward "--->\\|;\\|\\_<where\\_>" end t)
        (let ((ppss (save-excursion (syntax-ppss (match-beginning 0)))))
          (when (and (= (nth 0 ppss) depth) (not (nth 3 ppss))
                     (not (nth 4 ppss)))
            (push (cons (match-string-no-properties 0) (match-beginning 0))
                  found))))
      (nreverse found))))

(defun merkurius--indent-type-line ()
  "The indentation of a line of a type declaration's constructors: `--->'
one offset in; `;' under the `--->', or one offset in if the `--->' ends
its line; and the first constructor after such a `--->' two columns
further, to line up with those after `; '."
  (save-excursion
    (back-to-indentation)
    (let ((start (and (not (looking-at "%"))
                      (merkurius--type-declaration))))
      (when start
        (let* ((arrow (cdr (assoc "--->" (merkurius--type-separators
                                          start (point)))))
               (hanging (and arrow
                             (save-excursion
                               (goto-char (+ arrow 4))
                               (skip-chars-forward " \t")
                               (or (eolp) (looking-at "%"))))))
          (cond
           ((looking-at "--->") merkurius-indent-offset)
           ((not arrow) nil)
           ((looking-at ";")
            (if hanging
                merkurius-indent-offset
              (save-excursion (goto-char arrow) (current-column))))
           ((and hanging
                 (not (looking-at "where\\_>"))
                 (save-excursion
                   (forward-comment (- (point)))
                   (= (point) (+ arrow 4))))
            (+ merkurius-indent-offset 2))))))))

(defun merkurius-format-type ()
  "Lays out the type declaration at point with one constructor a line:
`--->' and `;' one offset in, and the constructors after them in one
column, as Mercury's library writes them. A `where' part goes on a line
of its own. A declaration with comments in it is left alone."
  (interactive)
  (save-excursion
    (back-to-indentation)
    (let ((start (merkurius--type-declaration)))
      (unless start
        (user-error "Not in a type declaration"))
      (goto-char start)
      (let ((end (save-excursion
                   (while (not (or (eobp)
                                   (progn (forward-comment (point-max))
                                          (merkurius--clause-end-p))))
                     (if (memq (char-syntax (char-after)) '(?\( ?\"))
                         (forward-sexp)
                       (forward-char)))
                   (point))))
        (when (save-excursion
                (goto-char start)
                (re-search-forward "%\\|/\\*" end t)
                (let ((ppss (syntax-ppss)))
                  (nth 4 ppss)))
          (user-error "The type declaration has comments; lay it out by hand"))
        (let* ((separators (merkurius--type-separators start end))
               (arrow (assoc "--->" separators)))
          (unless arrow
            (user-error "The type declaration has no `--->'"))
          (let* ((pieces nil)
                 (bounds (append separators (list (cons "." end))))
                 (head (merkurius--squash start (cdr arrow))))
            ;; Each piece: its separator and its text up to the next one.
            (while (cdr bounds)
              (let ((this (car bounds)) (next (cadr bounds)))
                (push (cons (car this)
                            (merkurius--squash
                             (+ (cdr this) (length (car this))) (cdr next)))
                      pieces))
              (setq bounds (cdr bounds)))
            (setq pieces (nreverse pieces))
            (let ((indent (make-string merkurius-indent-offset ?\s))
                  (lines (list head)))
              (dolist (piece pieces)
                (push (pcase (car piece)
                        ("--->" (concat indent "---> " (cdr piece)))
                        (";" (concat indent ";    " (cdr piece)))
                        (_ (concat indent "where " (cdr piece))))
                      lines))
              (delete-region start end)
              (goto-char start)
              (insert (mapconcat #'identity (nreverse lines) "\n")))))))))

(defun merkurius--squash (start end)
  "The text between START and END with its layout outside strings made
single spaces, or none after an opening bracket or before a closing one,
and trimmed."
  (let ((text "") (pos start))
    (save-excursion
      (goto-char start)
      (while (re-search-forward "[ \t\n\f\v]+" end t)
        (unless (nth 3 (save-excursion (syntax-ppss (match-beginning 0))))
          (setq text (concat text
                             (buffer-substring-no-properties
                              pos (match-beginning 0))
                             (if (or (memq (char-before (match-beginning 0))
                                           '(?\( ?\[ ?\{))
                                     (memq (char-after (match-end 0))
                                           '(?\) ?\] ?\})))
                                 ""
                               " "))
                pos (match-end 0))))
      (setq text (concat text (buffer-substring-no-properties pos end))))
    (string-trim text)))

;;;; Mode

(defvar merkurius-mode-map
  (let ((map (make-sparse-keymap)))
    (define-key map (kbd "C-c C-t") #'merkurius-format-type)
    map)
  "Keymap of `merkurius-mode'.")

;;;###autoload
(define-derived-mode merkurius-mode prog-mode "Merkurius"
  "Major mode for Mercury and Merkurius source code.

Indentation is by `merkurius-indent-offset' columns."
  :syntax-table merkurius-mode-syntax-table
  (setq-local comment-start "% ")
  (setq-local comment-start-skip "\\(?:%+\\|/\\*+\\)[ \t]*")
  (setq-local comment-end "")
  (setq-local indent-tabs-mode nil)
  (setq-local syntax-propertize-function merkurius--syntax-propertize)
  (setq-local font-lock-defaults '(merkurius-font-lock-keywords))
  (smie-setup merkurius-smie-grammar #'merkurius-smie-rules
              :forward-token #'merkurius--forward-token
              :backward-token #'merkurius--backward-token)
  (add-hook 'smie-indent-functions #'merkurius--clause-start-indent nil t)
  (add-hook 'smie-indent-functions #'merkurius--indent-declaration nil t)
  (add-hook 'smie-indent-functions #'merkurius--indent-type-line nil t)
  (add-hook 'smie-indent-functions #'merkurius--indent-in-call nil t)
  (add-hook 'smie-indent-functions #'merkurius--indent-try nil t)
  (add-hook 'smie-indent-functions #'merkurius--indent-try-goal nil t)
  (add-hook 'smie-indent-functions #'merkurius--indent-continuation nil t)
  (add-hook 'smie-indent-functions #'merkurius--indent-function-body nil t)
  (add-hook 'smie-indent-functions #'merkurius--indent-doc-comment nil t)
  (add-hook 'smie-indent-functions #'merkurius--indent-fixed nil t))

;;;###autoload
(add-to-list 'auto-mode-alist '("\\.m\\'" . merkurius-mode))

(provide 'merkurius-mode)

;;; merkurius-mode.el ends here
