import os
import numpy as np
from typing import Dict, Iterable, List, Tuple
from tqdm import tqdm
from cs336_basics.bpe_tokenizer.pre_tokenizer import PreTokenizer

class BPETokenizer:
    def __init__(self, vocab:Dict[int, bytes], merges:List[Tuple[bytes, bytes]], special_tokens:List[str] = None) -> None:
        """
        初始化BPE分词器
        """
        self.token_vocab = vocab
        # 将 merges 列表转换为字典，格式为 {(first, second): rank}
        # 因为排在前面的合并规则优先级更高（rank 更小），所以用 enumerate 的索引作为 rank
        self.merges = {pair: i for i, pair in enumerate(merges)}
        self.special_tokens = special_tokens if special_tokens else []
        self.special_token_bytes={t.encode("utf-8") for t in self.special_tokens}


        self.token_to_id: Dict[bytes,int] = {token: idx for idx, token in self.token_vocab.items()}
        self.pre_tokenizer = PreTokenizer(self.special_tokens)

        self.word_to_ids: Dict[bytes, List[int]] = {} # 缓存已经计算过的词的对应id序列
    
    @classmethod
    def from_files(cls, vocab_filepath: str, mergers_filepath: str, special_tokens: List[str] = None) -> 'BPETokenizer':
        """
        从文件加载BPE分词器
        
        Args:
            vocab_filepath: 词汇表文件路径
            mergers_filepath: 合并规则文件路径
            special_tokens: 特殊token列表
        
        Returns:
            BPETokenizer 实例
        """
        # 定义内部辅助函数，用于安全地读取 4 字节并转换为整数
        def read_int(f) -> int:
            b = f.read(4)
            if len(b) != 4:
                raise EOFError("文件意外结束，可能是文件损坏或格式不匹配")
            return int.from_bytes(b, byteorder='little')

        # 2. 读取 vocab
        vocab = {}
        with open(vocab_filepath, 'rb') as f:
            # 直接调用 read_int 获取词汇表大小
            vocab_size = read_int(f)
            
            # 读取每个token: <id(4字节)><长度(4字节)><token内容(bytes)>
            for _ in range(vocab_size):
                token_id = read_int(f)   
                token_len = read_int(f)  
                
                token = f.read(token_len)
                if len(token) != token_len:
                    raise EOFError("Token 内容读取不完整")
                vocab[token_id] = token
        
        # 3. 读取 merges
        merges = []
        with open(mergers_filepath, 'rb') as f:
            # 直接调用 read_int 获取合并规则数量
            merges_count = read_int(f)
            
            # 读取每个合并规则
            for _ in range(merges_count):
                first_len = read_int(f)  # 替换原有两行代码
                first = f.read(first_len)
                if len(first) != first_len:
                    raise EOFError("Merge 第一部分读取不完整")
                
                second_len = read_int(f) # 替换原有两行代码
                second = f.read(second_len)
                if len(second) != second_len:
                    raise EOFError("Merge 第二部分读取不完整")
                
                merges.append((first, second))
        
        return cls(vocab, merges, special_tokens)

    def calculate_token_ids(self, word: bytes) -> List[int]:
        """
        将一个bytes根据merges不断合并，得到其token ID序列
        """
        if word in self.token_to_id:          # 特殊/完整 token 直接返回
            return [self.token_to_id[word]]

        token_ids = []
        # 将每个字节作为独立的bytes对象
        bytes_list = [bytes([b]) for b in word]  # 将每个字节作为单独的bytes对象

        while len(bytes_list) > 1:
            # 一轮中可能同时满足多个合并规则，选择index最小的合并规则进行合并
            min_rule_idx = None
            min_merge_pos = None
            
            # 遍历当前字节列表中所有可能的合并规则
            for i in range(len(bytes_list) - 1):
                # pair = bytes_list[i] + bytes_list[i + 1]
                idx = self.merges.get((bytes_list[i],bytes_list[i+1]))
                if (idx is not None) and ((min_rule_idx is None) or (idx < min_rule_idx)):
                    # 找到一个更小的合并规则，更新最小index和位置
                    min_rule_idx = idx
                    min_merge_pos = i
            
            if min_rule_idx is None:
                # 没有可合并的规则
                break
            
            # 执行合并
            bytes_list[min_merge_pos:min_merge_pos + 2] = [bytes_list[min_merge_pos] + bytes_list[min_merge_pos + 1]]
        
        # 出循环说明已经合并完成，开始翻译为ids
        for part in bytes_list:
            try:
                id = self.token_to_id[part]
                token_ids.append(id)
            except KeyError:
                # 如果没有找到对应的ID，可能是未训练的token,暂时不处理
                print(f"Warning: Token {part} not found in vocabulary.")
                pass
        return token_ids
    
    def encode(self, text:str) -> List[int]:
        """
        将文本编码为BPE token ID列表
        """
        # 预分词，把str转为list[bytes]
        words = self.pre_tokenizer.pretokenize_iter([text]) # word是bytes
        ids = []
        for word in words:
            if word in self.special_token_bytes:
                # 如果是特殊token/其他单token，直接返回对应的ID
                ids.append(self.token_to_id[word])
            elif word in self.word_to_ids:
                # 如果已经计算过这个词，直接使用缓存
                ids.extend(self.word_to_ids[word])
            else:
                # 计算该词对应token ID序列
                token_ids = self.calculate_token_ids(word)
                self.word_to_ids[word] = token_ids  # 缓存结果
                ids.extend(self.word_to_ids[word])
        return ids
    
    def encode_iterable(self, iterable: Iterable[str]) -> Iterable[int]:
        """
        对可迭代对象（例如文件句柄）中的每个文本进行编码，每次调用返回一个token ID
        """
        words_iter = self.pre_tokenizer.pretokenize_iter(iterable)
        for word in words_iter:
            if word in self.special_token_bytes:
                # 如果是特殊token/其他单token，直接返回对应的ID
                yield self.token_to_id[word]
            elif word in self.word_to_ids:
                # 如果已经计算过这个词，直接使用缓存
                yield from self.word_to_ids[word]
            else:
                # 计算该词对应token ID序列
                token_ids = self.calculate_token_ids(word)
                self.word_to_ids[word] = token_ids
                yield from token_ids

    def encode_file_to_bin(self,input_path:os.PathLike,output_path:os.PathLike)->int:
        """
        将输入文件中的文本编码变为BPE token id列表
        """
        output_path = os.fspath(output_path)#把各种“路径类对象”统一转换成 Python 原生的 str 或 bytes 路径字符串。
        """
        os.path.abspath(output_path):把路径转成绝对路径
        os.path.dirname(...):取路径中的目录部分（去掉最后一段文件名）
        or ".":如果 dirname 返回空字符串，就用 "."（当前目录）兜底。
        os.makedirs(path, exist_ok=True):会把缺失的中间目录一并建出来。
        """
        os.makedirs(os.path.dirname(os.path.abspath(output_path)) or ".", exist_ok=True)
        dtype = np.uint16 if len(self.token_vocab) <= 65536 else np.uint32

        tmp_path = output_path + ".tmp"
        token_count = 0
        buf = []
        try:
            with open(tmp_path, "wb") as out, \
                open(input_path, "r", encoding="utf-8") as f:
                for tid in tqdm(self.encode_iterable(f), desc="编码"):
                    buf.append(tid)
                    if len(buf) >= 8192:
                        out.write(np.asarray(buf, dtype=dtype).tobytes())
                        token_count += len(buf)
                        buf.clear()
                if buf:
                    out.write(np.asarray(buf, dtype=dtype).tobytes())
                    token_count += len(buf)
            os.replace(tmp_path, output_path)   # 原子
        finally:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)

        print(f"保存至 {output_path}，共 {token_count} tokens，dtype={dtype}")
        return token_count

    def decode(self, ids: Iterable[int], end_token_id: int = None) -> str:
        """
        将BPE token ID列表解码为文本
        """
        text_bytes = b""
        for id in ids:
            if id in self.token_vocab:
                text_bytes += self.token_vocab[id]
            else:
                print(f"Warning: ID {id} not found in vocabulary.")
                continue

            if (end_token_id is not None) and (id == end_token_id):
                break
            
        return text_bytes.decode('utf-8', errors='ignore')

if __name__ == "__main__":
    special_tokens = ["<|endoftext|>"]
    vocab_path = "./data/TinyStories_train_10000_token_vocab.bin"
    mergers_path = "./data/TinyStories_train_10000_merges.bin"

    tokenizer = BPETokenizer.from_files(vocab_path, mergers_path, special_tokens)

    splits = [
        ("train", "./data/TinyStoriesV2-GPT4-train.txt",
                  "./data/TinyStories_train_10000_token_ids.bin"),
        ("valid", "./data/TinyStoriesV2-GPT4-valid.txt",
                  "./data/TinyStories_valid_10000_token_ids.bin"),
    ]

    for name, src, dst in splits:
        print(f"[{name}] 正在编码: {src} -> {dst}")
        n = tokenizer.encode_file_to_bin(src, dst)
        size = os.path.getsize(dst)
        print(f"[{name}] 完成: {n:,} tokens, {size:,} bytes "
              f"(校验: {size // np.dtype(np.uint16).itemsize:,} 应等于 {n:,})")
    # with open(input_path, 'r', encoding='utf-8') as f:
    #     text = f.read()

    # encoded_ids = tokenizer.encode(text)
    # print("Encoded IDs:", encoded_ids[:1000])

    # decoded_text = tokenizer.decode(encoded_ids[:1000])
    # print("Decoded Text:", decoded_text)

    # # 迭代器使用
    # token_list = []
    # with open(input_path, 'r', encoding='utf-8') as f:
    #     for id in tokenizer.encode_iterable(f):
    #         print(id, end=' ')
    #         token_list.append(id)
    #         if id == 999:
    #             break
    # decoded_text = tokenizer.decode(token_list)
    # print("\nDecoded Text:", decoded_text)
