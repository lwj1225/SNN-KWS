import os, torch, torchaudio, random
from torch.utils.data import Dataset
from pathlib import Path

LABELS_12 = ["yes", "no", "up", "down", "left", "right", "on", "off", "stop", "go", "silence", "unknown"]
SAMPLE_RATE = 16000
LENGTH = int(SAMPLE_RATE * 1.0)          # 1 秒
TIME_MASK_PARAM = int(0.1 * SAMPLE_RATE)  # 0.1 s

def load_list(txt):
    with open(txt) as f:
        return [l.strip() for l in f if l.strip()]

def time_mask_1d(wav, mask_len):
    """随机把一段连续的采样点置 0(1D 时间掩码）"""
    if wav.numel() <= mask_len:
        return wav
    start = random.randint(0, wav.numel() - mask_len)
    wav = wav.clone()
    wav[start:start + mask_len] = 0.0
    return wav
#   1D 时间掩码：随机把连续 0.1 s（1600 点）置 0，模拟丢包/噪声鲁棒。
#   仅在训练集启用，零计算开销。
class GSC12(Dataset):
    def __init__(self, root, split="training"):
        self.root = Path(root)
        self.split = split

        if split == "training":
            exclude = set(load_list(self.root / "validation_list.txt") +
                          load_list(self.root / "testing_list.txt"))
            files = [f for f in self._all_wav() if f not in exclude]
        elif split == "validation":
            files = load_list(self.root / "validation_list.txt")
        else:
            files = load_list(self.root / "testing_list.txt")
        self.files = files
        self.label2id = {w: i for i, w in enumerate(LABELS_12)}

        # ===== 新增：载入 background noise 文件列表，用于生成 silence 样本 =====
        bg_folder = self.root / "_background_noise_"
        if bg_folder.exists() and bg_folder.is_dir():
            # 只取 .wav 文件
            self.bg_files = [str(p) for p in bg_folder.glob("*.wav")]
        else:
            self.bg_files = []
        # 仅在 training split 下，添加虚拟的 silence 样本（从背景噪声中随机裁 1s）
        # 目标数量设为其他每类样本数量的平均值（近似平衡）
        if self.split == "training":
            # 统计每个词的样本数（排除 unknown/silence）
            counts = {}
            for f in self.files:
                word = f.split("/")[0]
                if word in ("unknown", "silence"):
                    continue
                counts[word] = counts.get(word, 0) + 1
            if len(counts) > 0:
                avg_per_class = int(sum(counts.values()) / len(counts))
            else:
                avg_per_class = 0
            # 如果 avg_per_class > 0 且有背景噪声文件，则添加相应数量的虚拟 silence 条目
            self.silence_token = "__silence__"
            if avg_per_class > 0 and len(self.bg_files) > 0:
                # 添加 avg_per_class 个虚拟 silence 条目到 self.files（文件名为特殊 token）
                # 这些条目将在 __getitem__ 中被识别并从 bg_files 抽取 1s 段
                self.files = list(self.files) + [self.silence_token] * avg_per_class
            else:
                # 如果没有背景噪声文件，仍然可以添加静音（全零）作为 fallback
                # 但数量设为 avg_per_class，以便训练时有静音样本
                if avg_per_class > 0:
                    self.files = list(self.files) + [self.silence_token] * avg_per_class

    def _all_wav(self):
        return [str(p.relative_to(self.root)).replace("\\", "/")
                for p in self.root.rglob("*.wav")]

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):                        #取样本
        item = self.files[idx]
        if item == "__silence__":
            # 如果有背景噪声文件，从中随机选择一个并裁取 1s 段
            if len(self.bg_files) > 0:
                bg_path = random.choice(self.bg_files)
                bg_wav, bg_sr = torchaudio.load(bg_path)  # (channels, samples) or (1, N)
                # 合并通道为单通道（取平均）以简化
                if bg_wav.dim() > 1 and bg_wav.size(0) > 1:
                    bg_wav = bg_wav.mean(dim=0, keepdim=True)
                # 重采样到目标采样率
                if bg_sr != SAMPLE_RATE:
                    bg_wav = torchaudio.functional.resample(bg_wav, bg_sr, SAMPLE_RATE)
                bg_wav = bg_wav[0]  # 1D tensor
                if bg_wav.numel() > LENGTH:
                    # 随机裁取连续 1s 段
                    start = random.randint(0, bg_wav.numel() - LENGTH)
                    wav = bg_wav[start:start + LENGTH]
                else:
                    # 不足 1s 时补零
                    wav = torch.cat([bg_wav, torch.zeros(LENGTH - bg_wav.numel())])
            else:
                # fallback：没有背景噪声文件，则使用全零静音
                wav = torch.zeros(LENGTH)
            # 训练时可对 silence 也施加 time mask（保持与其它样本一致）
            if self.split == "training":
                wav = time_mask_1d(wav, TIME_MASK_PARAM)
            return wav.unsqueeze(0), self.label2id["silence"]
        wav, sr = torchaudio.load(self.root / item)
        wav = torchaudio.functional.resample(wav, sr, SAMPLE_RATE)[0]
        wav = wav[:LENGTH] if wav.numel() >= LENGTH else \
              torch.cat([wav, torch.zeros(LENGTH - wav.numel())])
        # ===== 1D 时间掩码（仅训练集） =====
        if self.split == "training":
            wav = time_mask_1d(wav, TIME_MASK_PARAM)
        word = item.split("/")[0]
        if word not in self.label2id:
            word = "unknown"
        return wav.unsqueeze(0), self.label2id[word]
