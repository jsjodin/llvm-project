;;; check-indent.el --- How merkurius-mode re-indents files -*- lexical-binding: t -*-

;; Part of the LLVM Project, under the Apache License v2.0 with LLVM
;; Exceptions. See https://llvm.org/LICENSE.txt for license information.
;; SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

;; emacs --batch -L DIR -l check-indent.el OFFSET FILE...
;;
;; Re-indents each file with an offset of OFFSET and counts the lines that
;; change, leaving out comments in column 0, which lit's directives are.
;; With SHOW set in the environment, it prints each such line, old and new.
(require 'merkurius-mode)
(let* ((offset (string-to-number (pop command-line-args-left)))
       (files command-line-args-left)
       (changed-files 0) (changed-lines 0) (total 0))
  (setq command-line-args-left nil)
  (dolist (file files)
    (with-temp-buffer
      (insert-file-contents file)
      (merkurius-mode)
      (setq-local merkurius-indent-offset offset)
      (let ((before (split-string (buffer-string) "\n"))
            (n 0) (this 0))
        (condition-case err
            (indent-region (point-min) (point-max))
          (error (message "%s: ERROR %S" file err)))
        (dolist (line (split-string (buffer-string) "\n"))
          (let ((old (pop before)))
            (setq n (1+ n))
            ;; lit's directives, in column 0 wherever they are.
            (unless (or (equal old line)
                        (string-match-p "^%" old))
              (setq this (1+ this))
              (when (getenv "SHOW")
                (message "%s:%d\n  old: %s\n  new: %s" file n old line)))))
        (setq total (1+ total))
        (when (> this 0)
          (setq changed-files (1+ changed-files)
                changed-lines (+ changed-lines this))))))
  (message "%d files, %d changed, %d lines changed"
           total changed-files changed-lines))
