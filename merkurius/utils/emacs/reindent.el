;;; reindent.el --- Re-indent a file from scratch -*- lexical-binding: t -*-

;; Part of the LLVM Project, under the Apache License v2.0 with LLVM
;; Exceptions. See https://llvm.org/LICENSE.txt for license information.
;; SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

;; emacs --batch -L DIR -l reindent.el OFFSET IN OUT
;;
;; Strips every line's indentation from IN, indents it again with an offset
;; of OFFSET, and writes OUT.
(require 'merkurius-mode)
(let ((offset (string-to-number (pop command-line-args-left)))
      (in (pop command-line-args-left)) (out (pop command-line-args-left)))
  (with-temp-buffer
    (insert-file-contents in)
    (goto-char (point-min))
    (while (re-search-forward "^[ \t]+" nil t) (replace-match ""))
    (merkurius-mode)
    (setq-local merkurius-indent-offset offset)
    (indent-region (point-min) (point-max))
    (write-region (point-min) (point-max) out)))
