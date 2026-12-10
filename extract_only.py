"""
Treinamento do NeuralTE (versão PanTEon) no nível de superfamília,
usando a mesma estrutura de pastas do script do ResNet.

Estrutura de entrada aceita (dentro de --data-root/<dataset>/):

    Train/       Validation/ (opcional)      Test/
      classe_Gypsy/*.fasta                      (um FASTA ou mais por classe)
      classe_Copia/*.fasta
      ...
  ou, formato "um FASTA por classe" (igual ao PanTEon_Dividido_80_10_10):
      Gypsy.fasta
      Copia.fasta
      ...

Se não existir a pasta Validation, a validação é separada do Train de forma
estratificada (--validation-split), como o script do ResNet faz com random_split.

O script usa o NeuralTE.py original do PanTEon (sem modificá-lo): ele é
carregado de <panteon-dir>/Classifiers/NeuralTE.py e usa
<panteon-dir>/data e <panteon-dir>/tools (RepeatPeps.lib, TEClasses.tsv,
ltrsearch, itrsearch). Também precisa de BLAST+ (makeblastdb e blastx) no PATH.

Modo --extract-only: só extrai/cacheia as features (run-dir/<dataset>/features/*.npz)
e encerra, sem importar TensorFlow nem treinar. Copie a pasta features/ para a
máquina de treino e rode sem --extract-only.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import random
import re
import shutil
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

FASTA_EXT = (".fa", ".fasta", ".fna", ".fas")


# --------------------------------------------------------------------------
# Descoberta de classes / leitura das pastas (mesma lógica do script ResNet)
# --------------------------------------------------------------------------
def _strip_prefix(name: str) -> str:
    return name.replace("classe_", "", 1) if name.startswith("classe_") else name


def discover_classes(data_root: Path, dataset: str, split: str = "Train"):
    """Retorna {nome_da_classe: [arquivos FASTA]} ordenado por nome da classe."""
    split_dir = data_root / dataset / split
    if not split_dir.is_dir():
        raise FileNotFoundError(f"Pasta não encontrada: {split_dir}")

    classes: dict[str, list[Path]] = {}

    # Formato 1: Train/classe_X/*.fasta
    for folder in sorted(split_dir.glob("classe_*")):
        if not folder.is_dir():
            continue
        files = sorted(
            f for f in folder.iterdir() if f.suffix.lower() in FASTA_EXT
        )
        if files:
            classes[_strip_prefix(folder.name)] = files

    # Formato 2: Train/X.fasta (um FASTA por classe)
    if not classes:
        for f in sorted(split_dir.iterdir()):
            if f.is_file() and f.suffix.lower() in FASTA_EXT:
                classes.setdefault(_strip_prefix(f.stem), []).append(f)

    if not classes:
        raise FileNotFoundError(
            f"Nenhuma classe (pasta classe_* ou arquivo FASTA) em {split_dir}"
        )
    return dict(sorted(classes.items()))


def sanitize_label(name: str) -> str:
    # o NeuralTE lê o rótulo depois do '#', então não pode ter espaço/tab/#
    return re.sub(r"[\s#]+", "_", name)


def iter_fasta(path: Path):
    header, chunks = None, []
    with open(path, "r") as fh:
        for line in fh:
            if line.startswith(">"):
                if header is not None:
                    yield header, "".join(chunks)
                header, chunks = line[1:].strip(), []
            else:
                chunks.append(line.strip())
    if header is not None:
        yield header, "".join(chunks)


def build_records(class_files, compat_headers: bool):
    """
    Lê os FASTAs por classe e devolve [(uid, label, descricao, seq), ...] na
    ordem determinística (classes ordenadas, arquivos ordenados). O uid inclui
    o índice global, então é estável entre execuções (necessário p/ retomar).

    IMPORTANTE: a descrição precisa ter UM único token (aqui 'x'). O
    identify_terminals() do NeuralTE casa o resultado do ltrsearch/itrsearch
    usando só os dois primeiros tokens do cabeçalho; com descrições de várias
    palavras ("Danio rerio") o casamento falha e LTR/TIR ficam vazios.
    Com compat_headers=True a descrição original é mantida (comportamento
    idêntico ao do PanTEon), trocando 'LTR' por 'PTF' como o PanTEon faz.
    """
    clean = re.compile(r"[^ACGTN]")
    records = []
    for class_name, files in class_files.items():
        label = sanitize_label(class_name)
        for f in files:
            for header, seq in iter_fasta(f):
                seq = clean.sub("", seq.upper())
                if not seq:
                    continue
                first = header.split()[0].split("#")[0]
                uid = f"{len(records):07d}_" + re.sub(r"[^A-Za-z0-9._-]", "_", first)[:60]
                if compat_headers:
                    desc = " ".join(header.split()[1:]).replace("LTR", "PTF")
                    desc = desc.replace("ITR", "PTI") or "x"
                else:
                    desc = "x"
                records.append((uid, label, desc, seq))
    return records


def write_records_fasta(records, out_fasta: Path):
    with open(out_fasta, "w") as out:
        for uid, label, desc, seq in records:
            out.write(f">{uid}#{label} {desc}\n{seq}\n")


# --------------------------------------------------------------------------
# NeuralTE
# --------------------------------------------------------------------------
def ensure_panteon_files(panteon_dir: Path):
    required = [
        panteon_dir / "Classifiers" / "NeuralTE.py",
        panteon_dir / "data" / "RepeatPeps.lib",
        panteon_dir / "data" / "TEClasses.tsv",
        panteon_dir / "tools" / "ltrsearch",
        panteon_dir / "tools" / "itrsearch",
    ]
    missing = [str(p) for p in required if not p.exists()]
    if missing:
        raise FileNotFoundError(
            "Arquivos do PanTEon necessários não encontrados:\n  "
            + "\n  ".join(missing)
        )
    # zip/cópia costuma perder o bit de execução
    for tool in ("ltrsearch", "itrsearch"):
        p = panteon_dir / "tools" / tool
        if not os.access(p, os.X_OK):
            p.chmod(p.stat().st_mode | 0o111)
    for exe in ("makeblastdb", "blastx"):
        if shutil.which(exe) is None:
            raise RuntimeError(
                f"'{exe}' não está no PATH (instale o BLAST+, ex.: conda install -c bioconda blast)"
            )


def import_neuralte(panteon_dir: Path):
    path = panteon_dir / "Classifiers" / "NeuralTE.py"
    spec = importlib.util.spec_from_file_location("NeuralTE", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules["NeuralTE"] = module  # necessário p/ ProcessPoolExecutor
    spec.loader.exec_module(module)
    return module


def configure_neuralte(NeuralTE, class_to_id: dict):
    NeuralTE.all_wicker_class = dict(class_to_id)
    NeuralTE.class_num = len(class_to_id)
    NeuralTE.inverted_all_wicker_class = {v: k for k, v in class_to_id.items()}


def _chunk_bounds(n: int, chunk_size: int):
    """Divide n itens em blocos de tamanho ~igual e >= chunk_size (sem bloco minúsculo)."""
    n_chunks = max(1, n // chunk_size)
    base, rem = divmod(n, n_chunks)
    bounds, start = [], 0
    for i in range(n_chunks):
        end = start + base + (1 if i < rem else 0)
        bounds.append((start, end))
        start = end
    return bounds


def extract_features(NeuralTE, split: str, class_files, class_to_id, run_dir: Path,
                     panteon_dir: Path, threads: int, compat_headers: bool,
                     force: bool, chunk_size: int):
    """
    Gera (ou carrega do cache) a matriz de features do NeuralTE para um split.

    A extração (blastx + ltr/itr) é feita em blocos de ~chunk_size sequências;
    cada bloco concluído é gravado em disco. Se o processo cair, ao reexecutar
    só os blocos que faltam são recalculados.
    """
    feat_dir = run_dir / "features"
    chunk_dir = feat_dir / "chunks"
    chunk_dir.mkdir(parents=True, exist_ok=True)
    cache = feat_dir / f"{split}.npz"
    classes_json = feat_dir / "classes.json"

    if cache.exists() and not force:
        if classes_json.exists() and json.loads(classes_json.read_text()) != class_to_id:
            raise ValueError(
                "As classes mudaram desde o cache de features. "
                "Use --force-features para recalcular."
            )
        data = np.load(cache, allow_pickle=False)
        print(f"[{split}] features carregadas do cache: {cache} {data['X'].shape}")
        return data["X"], data["Y"], list(data["ids"])

    records = build_records(class_files, compat_headers)
    n = len(records)
    bounds = _chunk_bounds(n, chunk_size)

    # assinatura do split: se os dados/parâmetros mudarem, os blocos antigos não valem
    signature = {"n": n, "chunks": bounds, "classes": class_to_id,
                 "compat": compat_headers, "first": records[0][0], "last": records[-1][0]}
    sig_path = chunk_dir / f"{split}.signature.json"
    if sig_path.exists() and json.loads(sig_path.read_text()) != json.loads(json.dumps(signature)):
        if not force:
            raise ValueError(
                f"[{split}] os blocos parciais em {chunk_dir} foram gerados com outros "
                "dados/parâmetros (inclui --chunk-size). Use --force-features para recomeçar."
            )
    if force:
        for old in chunk_dir.glob(f"{split}_chunk_*.npz"):
            old.unlink()
    sig_path.write_text(json.dumps(signature))

    print(f"[{split}] {n} sequências em {len(bounds)} bloco(s) de ~{n // len(bounds)} "
          "(blastx + ltr/itr)...", flush=True)

    t_start = time.time()
    done_new = 0
    for k, (start, end) in enumerate(bounds):
        chunk_file = chunk_dir / f"{split}_chunk_{k:05d}.npz"
        if chunk_file.exists():
            print(f"[{split}] bloco {k + 1}/{len(bounds)} já pronto, pulando", flush=True)
            continue

        t0 = time.time()
        work_dir = run_dir / "work" / f"{split}_chunk_{k:05d}"
        if work_dir.exists():
            shutil.rmtree(work_dir)  # restos de uma execução interrompida
        work_dir.mkdir(parents=True)
        # o FASTA de entrada NÃO pode ficar dentro de work_dir (o load_data copia
        # o arquivo para lá e dá SameFileError)
        input_dir = run_dir / "input"
        input_dir.mkdir(parents=True, exist_ok=True)
        fasta = input_dir / f"{split}_chunk_{k:05d}.fasta"
        write_records_fasta(records[start:end], fasta)

        X, Y, seq_names, _, _ = NeuralTE.load_data(
            NeuralTE.internal_kmer_sizes,
            NeuralTE.terminal_kmer_sizes,
            str(fasta),
            str(work_dir),
            str(panteon_dir),
            max(1, min(threads, end - start)),
        )
        ids = np.array([s[0] for s in seq_names])
        tmp = chunk_dir / f"{split}_chunk_{k:05d}.tmp.npz"
        np.savez(tmp, X=X, Y=Y, ids=ids)
        os.replace(tmp, chunk_file)  # gravação atômica
        shutil.rmtree(work_dir, ignore_errors=True)
        fasta.unlink(missing_ok=True)

        done_new += 1
        elapsed = time.time() - t_start
        remaining = len(bounds) - (k + 1)
        # ETA com base só nos blocos calculados nesta execução
        eta = elapsed / done_new * remaining
        print(f"[{split}] bloco {k + 1}/{len(bounds)} ok em {time.time() - t0:.0f}s "
              f"| restantes: {remaining} | ETA ~{eta / 60:.0f} min", flush=True)

    # junta os blocos na ordem
    Xs, Ys, IDs = [], [], []
    for k in range(len(bounds)):
        d = np.load(chunk_dir / f"{split}_chunk_{k:05d}.npz", allow_pickle=False)
        Xs.append(d["X"])
        Ys.append(d["Y"])
        IDs.append(d["ids"])
    X, Y, out_ids = np.concatenate(Xs), np.concatenate(Ys), np.concatenate(IDs)
    if len(Y) != n:
        raise RuntimeError(f"[{split}] esperado {n} sequências, obtido {len(Y)}")

    np.savez(cache, X=X, Y=Y, ids=out_ids)
    classes_json.write_text(json.dumps(class_to_id, indent=2))
    for k in range(len(bounds)):
        (chunk_dir / f"{split}_chunk_{k:05d}.npz").unlink(missing_ok=True)
    sig_path.unlink(missing_ok=True)
    print(f"[{split}] features prontas {X.shape} em {(time.time() - t_start) / 60:.1f} min")
    return X, Y, list(out_ids)


# --------------------------------------------------------------------------
# Treino / avaliação
# --------------------------------------------------------------------------
def set_seed(seed: int):
    import tensorflow as tf

    random.seed(seed)
    np.random.seed(seed)
    tf.keras.utils.set_random_seed(seed)


def make_callbacks(tf, model_unused, X_val, y_val, run_dir: Path, args):
    from sklearn.metrics import f1_score

    class ValMetrics(tf.keras.callbacks.Callback):
        """Calcula val_acc / val_wf1 / val_mf1 (sklearn) e injeta nos logs
        para que os callbacks seguintes possam monitorá-los."""

        def on_epoch_end(self, epoch, logs=None):
            logs = logs if logs is not None else {}
            probs = self.model.predict(X_val, batch_size=args.batch_size, verbose=0)
            pred = probs.argmax(axis=1)
            logs["val_acc"] = float((pred == y_val).mean())
            logs["val_wf1"] = float(f1_score(y_val, pred, average="weighted", zero_division=0))
            logs["val_mf1"] = float(f1_score(y_val, pred, average="macro", zero_division=0))

    class PrintEpoch(tf.keras.callbacks.Callback):
        def on_epoch_end(self, epoch, logs=None):
            logs = logs or {}
            lr = float(self.model.optimizer.learning_rate)
            print(
                f"epoch={epoch + 1:03d} loss={logs.get('loss', float('nan')):.4f} "
                f"val_loss={logs.get('val_loss', float('nan')):.4f} "
                f"valid_acc={logs.get('val_acc', float('nan')):.4f} "
                f"val_wF1={logs.get('val_wf1', float('nan')):.4f} "
                f"val_mF1={logs.get('val_mf1', float('nan')):.4f} lr={lr:.2e}",
                flush=True,
            )

    class BestSaver(tf.keras.callbacks.Callback):
        """Salva o melhor modelo (resume-safe: guarda o melhor valor em JSON)."""

        def __init__(self, path: Path, meta: Path, monitor: str):
            super().__init__()
            self.path, self.meta, self.monitor = path, meta, monitor
            self.best = -np.inf
            if meta.exists():
                self.best = json.loads(meta.read_text()).get("best", -np.inf)

        def on_epoch_end(self, epoch, logs=None):
            value = (logs or {}).get(self.monitor)
            if value is not None and value > self.best:
                self.best = float(value)
                self.model.save(self.path)
                self.meta.write_text(json.dumps({"monitor": self.monitor,
                                                 "best": self.best, "epoch": epoch + 1}))
                print(f"Novo melhor modelo salvo: {self.path} ({self.monitor}={value:.4f})",
                      flush=True)

    best_path = run_dir / "best.keras"
    callbacks = [
        ValMetrics(),  # precisa vir primeiro
        PrintEpoch(),
        BestSaver(best_path, run_dir / "best_meta.json", args.monitor),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor=args.monitor, mode="max", factor=0.01,
            patience=args.lr_patience, verbose=1),
        tf.keras.callbacks.EarlyStopping(
            monitor=args.monitor, mode="max", patience=args.es_patience),
        tf.keras.callbacks.CSVLogger(str(run_dir / "history.csv"), append=args.resume),
        tf.keras.callbacks.BackupAndRestore(backup_dir=str(run_dir / "backup")),
    ]
    return callbacks, best_path


def save_confusion_matrix(cm, class_names, out_png: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    n = len(class_names)
    size = max(8, 0.55 * n)
    cm_norm = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)
    fig, ax = plt.subplots(figsize=(size, size * 0.85))
    im = ax.imshow(cm_norm, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(n))
    ax.set_yticks(range(n))
    ax.set_xticklabels(class_names, rotation=90)
    ax.set_yticklabels(class_names)
    ax.set_xlabel("Predito")
    ax.set_ylabel("Real")
    if n <= 30:
        for i in range(n):
            for j in range(n):
                if cm[i, j]:
                    ax.text(j, i, int(cm[i, j]), ha="center", va="center",
                            color="white" if cm_norm[i, j] > 0.5 else "black", fontsize=8)
    fig.colorbar(im, ax=ax, fraction=0.03, label="Fração por classe real")
    fig.tight_layout()
    fig.savefig(out_png, dpi=200)
    plt.close(fig)


def evaluate_test(model, X_test, y_test, ids_test, class_names, run_dir: Path, batch_size: int):
    from sklearn.metrics import (accuracy_score, classification_report,
                                 confusion_matrix, f1_score, precision_score,
                                 recall_score)

    probs = model.predict(X_test, batch_size=batch_size, verbose=0)
    pred = probs.argmax(axis=1)
    labels = list(range(len(class_names)))

    metrics = {
        "accuracy": accuracy_score(y_test, pred),
        "f1_weighted": f1_score(y_test, pred, average="weighted", zero_division=0),
        "f1_macro": f1_score(y_test, pred, average="macro", zero_division=0),
        "precision_weighted": precision_score(y_test, pred, average="weighted", zero_division=0),
        "recall_weighted": recall_score(y_test, pred, average="weighted", zero_division=0),
        "n_test": int(len(y_test)),
    }
    report = classification_report(y_test, pred, labels=labels, target_names=class_names,
                                   zero_division=0, digits=4)
    cm = confusion_matrix(y_test, pred, labels=labels)

    (run_dir / "test_metrics.json").write_text(json.dumps(metrics, indent=2))
    (run_dir / "test_classification_report.txt").write_text(report)
    np.savetxt(run_dir / "confusion_matrix.csv", cm, fmt="%d", delimiter=",",
               header=",".join(class_names), comments="")
    save_confusion_matrix(cm, class_names, run_dir / "confusion_matrix.png")
    with open(run_dir / "test_predictions.csv", "w") as fh:
        fh.write("id,true,pred,prob\n")
        for i, uid in enumerate(ids_test):
            fh.write(f"{uid},{class_names[y_test[i]]},{class_names[pred[i]]},{probs[i].max():.4f}\n")

    print("\n=== TESTE ===")
    for k, v in metrics.items():
        print(f"{k}: {v:.4f}" if isinstance(v, float) else f"{k}: {v}")
    print(report)
    return metrics


def main():
    parser = argparse.ArgumentParser(
        description="Treinamento do NeuralTE (PanTEon) no nível de superfamília"
    )
    parser.add_argument("--dataset", "-d", required=True,
                        help="Nome do dataset, por exemplo panteon-original")
    parser.add_argument("--data-root", default="Data",
                        help="Pasta contendo os datasets (Train/Validation/Test)")
    parser.add_argument("--panteon-dir", default="PanTEon-main",
                        help="Pasta do repositório PanTEon (Classifiers, data, tools)")
    parser.add_argument("--run-dir", default="runs/neuralte",
                        help="Pasta onde o melhor modelo e relatórios serão salvos")
    parser.add_argument("--epochs", "-e", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--validation-split", type=float, default=0.2,
                        help="Usado só se não existir a pasta Validation")
    parser.add_argument("--threads", "-t", type=int, default=os.cpu_count() or 1,
                        help="Processos para blastx/ltrsearch/k-mers")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--monitor", default="val_wf1",
                        choices=["val_wf1", "val_mf1", "val_acc", "val_f1_m"],
                        help="Métrica (maior é melhor) para best model/early stopping/LR")
    parser.add_argument("--lr-patience", type=int, default=10)
    parser.add_argument("--es-patience", type=int, default=50)
    parser.add_argument("--resume", action="store_true",
                        help="Retoma o treino interrompido (BackupAndRestore)")
    parser.add_argument("--chunk-size", type=int, default=2000,
                        help="Sequências por bloco na extração de features; cada bloco "
                             "concluído é salvo e pulado se o script for reexecutado")
    parser.add_argument("--force-features", action="store_true",
                        help="Recalcula as features mesmo havendo cache")
    parser.add_argument("--panteon-compat-headers", action="store_true",
                        help="Mantém a descrição original do cabeçalho (idêntico ao PanTEon)")
    parser.add_argument("--extract-only", action="store_true",
                        help="Só extrai/cacheia as features (Train/Validation/Test) e sai, "
                             "sem importar TensorFlow nem treinar")
    args = parser.parse_args()

    data_root = Path(args.data_root)
    panteon_dir = Path(args.panteon_dir).resolve()
    run_dir = Path(args.run_dir) / args.dataset
    run_dir.mkdir(parents=True, exist_ok=True)

    ensure_panteon_files(panteon_dir)

    # ---- classes
    train_files = discover_classes(data_root, args.dataset, "Train")
    test_files = discover_classes(data_root, args.dataset, "Test")
    val_dir = data_root / args.dataset / "Validation"
    val_files = discover_classes(data_root, args.dataset, "Validation") if val_dir.is_dir() else None

    train_classes = list(train_files)
    extra = set(test_files) - set(train_classes)
    if extra or (val_files and set(val_files) - set(train_classes)):
        raise ValueError(f"Test/Validation tem classes ausentes no Train: {sorted(extra)}")
    if set(test_files) != set(train_classes):
        print(f"AVISO: classes ausentes no Test: {sorted(set(train_classes) - set(test_files))}")

    class_names = [sanitize_label(c) for c in train_classes]
    class_to_id = {name: i for i, name in enumerate(class_names)}
    # nomes originais -> sanitizados (para ler os dicts por classe)
    rename = dict(zip(train_classes, class_names))
    train_files = {rename[k]: v for k, v in train_files.items()}
    test_files = {rename[k]: v for k, v in test_files.items()}
    if val_files:
        val_files = {rename[k]: v for k, v in val_files.items()}

    print(f"Classes detectadas ({len(class_names)}): {class_names}")

    # ---- NeuralTE
    NeuralTE = import_neuralte(panteon_dir)
    configure_neuralte(NeuralTE, class_to_id)

    # ---- features (extração antes de criar o modelo: usa multiprocessing)
    X_train, y_train, ids_train = extract_features(
        NeuralTE, "Train", train_files, class_to_id, run_dir, panteon_dir,
        args.threads, args.panteon_compat_headers, args.force_features,
        args.chunk_size)
    if val_files:
        X_val, y_val, ids_val = extract_features(
            NeuralTE, "Validation", val_files, class_to_id, run_dir, panteon_dir,
            args.threads, args.panteon_compat_headers, args.force_features,
            args.chunk_size)
    X_test, y_test, ids_test = extract_features(
        NeuralTE, "Test", test_files, class_to_id, run_dir, panteon_dir,
        args.threads, args.panteon_compat_headers, args.force_features,
        args.chunk_size)

    if args.extract_only:
        print(f"\nExtração concluída. Copie a pasta para a máquina de treino:\n"
              f"  {run_dir / 'features'}")
        return

    # ---- TensorFlow (só depois da extração)
    import tensorflow as tf
    for gpu in tf.config.list_physical_devices("GPU"):
        try:
            tf.config.experimental.set_memory_growth(gpu, True)
        except RuntimeError:
            pass
    set_seed(args.seed)
    print(f"Devices: {tf.config.list_physical_devices()}")

    if not val_files:
        from sklearn.model_selection import train_test_split
        idx = np.arange(len(y_train))
        counts = Counter(y_train.tolist())
        stratify = y_train if min(counts.values()) >= 2 else None
        tr_idx, va_idx = train_test_split(idx, test_size=args.validation_split,
                                          random_state=args.seed, stratify=stratify)
        X_val, y_val, ids_val = X_train[va_idx], y_train[va_idx], [ids_train[i] for i in va_idx]
        X_train, y_train, ids_train = X_train[tr_idx], y_train[tr_idx], [ids_train[i] for i in tr_idx]

    num_classes = len(class_names)
    print(f"Train={len(y_train)} Val={len(y_val)} Test={len(y_test)} "
          f"features={X_train.shape[1]}")

    # ---- modelo (arquitetura original do NeuralTE)
    if not args.resume and (run_dir / "backup").exists():
        shutil.rmtree(run_dir / "backup")
    if not args.resume:
        (run_dir / "best_meta.json").unlink(missing_ok=True)
    model = NeuralTE.get_model(str(run_dir / "model_init"), NeuralTE.X_feature_len, num_classes)
    model.compile(
        loss="categorical_crossentropy",
        optimizer=tf.keras.optimizers.Adam(learning_rate=args.learning_rate),
        metrics=["accuracy", NeuralTE.f1_m],
    )
    model.summary()

    Y_train_oh = tf.keras.utils.to_categorical(y_train, num_classes).astype("float32")
    Y_val_oh = tf.keras.utils.to_categorical(y_val, num_classes).astype("float32")
    X_train = X_train.astype("float32")
    X_val = X_val.astype("float32")
    X_test = X_test.astype("float32")

    batch_size = min(args.batch_size, len(X_train), len(X_val))
    args.batch_size = batch_size
    train_ds = (tf.data.Dataset.from_tensor_slices((X_train, Y_train_oh))
                .shuffle(min(len(X_train), 10000), seed=args.seed, reshuffle_each_iteration=True)
                .batch(batch_size).prefetch(tf.data.AUTOTUNE))
    val_ds = (tf.data.Dataset.from_tensor_slices((X_val, Y_val_oh))
              .batch(batch_size).prefetch(tf.data.AUTOTUNE))

    callbacks, best_path = make_callbacks(tf, model, X_val, y_val, run_dir, args)

    start_time = time.time()
    model.fit(train_ds, epochs=args.epochs, validation_data=val_ds,
              callbacks=callbacks, verbose=0)
    elapsed = time.time() - start_time

    # ---- avaliação final no Test com o melhor modelo (selecionado na validação)
    best = tf.keras.models.load_model(best_path, compile=False,
                                      custom_objects={"f1_m": NeuralTE.f1_m})
    evaluate_test(best, X_test, y_test, ids_test, class_names, run_dir, batch_size)
    (run_dir / "classes.json").write_text(json.dumps(class_to_id, indent=2))

    print("Treinamento concluído.")
    print(f"Melhor {args.monitor}: {json.loads((run_dir / 'best_meta.json').read_text())['best']:.4f}")
    print(f"Tempo total de treino: {elapsed:.2f} segundos")
    print(f"Checkpoint salvo em: {best_path}")


if __name__ == "__main__":
    main()