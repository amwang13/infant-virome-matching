#!/bin/bash
# Cluster paths and scheduler accounts are parameterised: set $WORK, $PROJECT and
# $CONDA_ROOT for your site, and replace the YOUR_* scheduler fields, before running.
# Quantify every sample against BOTH novel references in one task.
#
# Two changes from the single-reference version. The reads are fetched once and aligned
# twice, because fetching dominates the runtime and the previous arrangement would have
# downloaded 221 samples twice over. And the fetch now prefers the SRA Open Data mirror,
# measured at ~40 MB/s from this cluster against ~2 MB/s for the EBI path, with EBI kept
# as an automatic fallback; the log records which path each task used.
#
# Detection rules are the catalogue pass's rules unchanged — bowtie2 end-to-end defaults,
# no trimming, no MAPQ filter, detection at >= 0.50 covered fraction — so a novel table
# can be concatenated with the catalogue table without a scale mismatch. The only thing
# that differs between the two outputs of one task is which reference is on the other side.
#
# Reads and BAMs are deleted under every exit path, including scheduler kills: 221 samples
# of raw reads is roughly 0.6 TB and must never accumulate.
#
#SBATCH --job-name=gv_nov2
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --cpus-per-task=6
#SBATCH --mem=24G
#SBATCH --time=10:00:00
#SBATCH --output=$WORK/logs/nov2_%A_%a.log
set -uo pipefail
CONDA=$CONDA_ROOT
source "$CONDA/etc/profile.d/conda.sh"; conda activate gv_rev
FASTERQ=$WORK/tools/sratoolkit/bin/fasterq-dump

W=$WORK/work/p22
LIST=$W/runlist.tsv
TAGS="disc64 all102"

i=$SLURM_ARRAY_TASK_ID
RUN=$(awk -F'\t' -v i="$i" 'NR==i{print $1}' "$LIST")
[ -z "$RUN" ] && { echo "no run for task $i"; exit 0; }

# nothing to do only when BOTH outputs already exist
need=""
for t in $TAGS; do
  mkdir -p "$W/novprof_$t"
  [ -s "$W/novprof_$t/$RUN.novel.tsv.gz" ] || need="$need $t"
  [ -s "$W/call_$t/novel/novel.1.bt2" ] || [ -s "$W/call_$t/novel/novel.1.bt2l" ] \
    || { echo "FAIL index missing for $t"; exit 1; }
done
[ -z "$need" ] && { echo "SKIP $RUN both references done"; exit 0; }

find "$W/tmp2" -maxdepth 1 -mindepth 1 -type d -mmin +900 -exec rm -rf {} + 2>/dev/null || true
TD=$W/tmp2/$RUN; rm -rf "$TD"; mkdir -p "$TD"; cd "$TD"
trap 'cd /; rm -rf "$TD"' EXIT
trap 'cd /; rm -rf "$TD"; exit 143' TERM INT

echo "== $RUN: fetch (need:$need) =="
got=0
if [ -x "$FASTERQ" ]; then
  if timeout 7200 "$FASTERQ" --split-3 --skip-technical -e 4 -t "$TD" -O "$TD" "$RUN" >fq.log 2>&1; then
    for f in "$RUN"_1.fastq "$RUN"_2.fastq "$RUN".fastq; do [ -s "$f" ] && gzip -1 "$f"; done
    [ -s "${RUN}_1.fastq.gz" ] && mv "${RUN}_1.fastq.gz" r1.fastq.gz
    [ -s "${RUN}_2.fastq.gz" ] && mv "${RUN}_2.fastq.gz" r2.fastq.gz
    [ ! -s r1.fastq.gz ] && [ -s "${RUN}.fastq.gz" ] && mv "${RUN}.fastq.gz" r1.fastq.gz
    [ -s r1.fastq.gz ] && { got=1; echo "  mirror ok"; }
  fi
fi
if [ "$got" -eq 0 ]; then
  echo "  falling back to EBI"
  URLS=$(awk -F'\t' -v i="$i" 'NR==i{print $2}' "$LIST" | tr ';' '\n' | grep -v '^$')
  [ -z "$URLS" ] && { echo "FAIL no fastq_ftp for $RUN"; exit 1; }
  n=0
  for u in $URLS; do
    n=$((n+1)); ok=0
    for attempt in 1 2 3; do
      if curl -sL --retry 2 --retry-delay 15 --max-time 7200 \
              --speed-limit 51200 --speed-time 120 \
              -o "r$n.fastq.gz" "https://$u" && gzip -t "r$n.fastq.gz" 2>/dev/null; then
        ok=1; break
      fi
      rm -f "r$n.fastq.gz"; sleep $((attempt*60))
    done
    [ $ok -eq 1 ] || { echo "FAIL fetch $RUN"; exit 1; }
  done
fi

if [ -f r2.fastq.gz ]; then IN="-1 r1.fastq.gz -2 r2.fastq.gz"; else IN="-U r1.fastq.gz"; fi

for t in $need; do
  echo "== $RUN: map against $t =="
  IDX=$W/call_$t/novel/novel
  # streamed into a sorted BAM so no SAM lands on disk; PIPESTATUS because a pipe's exit
  # status is the last command's, which would hide an aligner failure
  bowtie2 -x "$IDX" $IN -p "${SLURM_CPUS_PER_TASK:-6}" --no-unal 2>bt.err \
    | samtools sort -@ 2 -m 1G -o aln.bam - 2>st.err
  RC=${PIPESTATUS[0]}
  [ "$RC" -eq 0 ] || { echo "FAIL bowtie2 $t rc=$RC"; tail -3 bt.err; exit 1; }
  coverm contig -b aln.bam -m covered_fraction mean count \
         --min-covered-fraction 0 -t "${SLURM_CPUS_PER_TASK:-6}" > cov.tsv 2>cm.err \
    || { echo "FAIL coverm $t"; tail -3 cm.err; exit 1; }
  rm -f aln.bam
  awk -F'\t' 'NR==1 || $2>0' cov.tsv | gzip -c > "$W/novprof_$t/$RUN.novel.tsv.gz"
  echo "  $t rows with coverage: $(zcat "$W/novprof_$t/$RUN.novel.tsv.gz" | tail -n +2 | wc -l)"
  rm -f cov.tsv
done
rm -f r*.fastq.gz
echo "DONE $RUN"
