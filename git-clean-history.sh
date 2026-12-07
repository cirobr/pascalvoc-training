#!/bin/bash/
#git latest
git checkout --orphan latest_branch #1
git add -A #2
git commit -am "cleanup history" #3
git branch -D main #4
git branch -m main #5
git push -f origin main #6
