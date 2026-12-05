"""
预分词的作用：
读入语料<-太大需要划分，记录划分的位置
    先1MB依次遍历，记录下可能的切分位置
    按照target_batch的大小，再次记录下划分位置
    结合前两个函数，为每个worker分配一次处理的大小，worker的大小需要考虑可用的cpu数目和内存
建立词频
    串行或者并行，得到batch的起始索引和结束索引之后，就可以读这部分的文件，划分为词，最后汇总
将字符串转换为bytes
"""
from typing import Iterable,BinaryIO,Optional,Counter,Iterator
import regex as re
import os
import logging
from concurrent.futures import ProcessPoolExecutor,as_completed
from tqdm import tqdm

logger = logging.getLogger(__name__)
def _count_batch_worker(args):
    """
    读一个 batch 的文档 → 统计局部词频 → 返回局部 Counter。

    input_path	    输入文件路径，所有 worker 共享同一个输入文件
    doc_offsets	    文档偏移表，记录每个文档在文件中的位置（起始偏移 / 长度）
    start	            本 batch 的起始文档下标
    end	            本 batch 的结束文档下标（通常不包含 e，即 [s, e)）
    preprocessor	预处理器对象，包含读取、分词、统计等方法
    """
    input_path,doc_offsets,start_idx,end_idx,preprocessor=args
    docs=preprocessor._read_batch(input_path,doc_offsets,start_idx,end_idx)
    local=Counter()
    preprocessor.build_word_frequency(docs,local)
    return local

MAX_WORKERS_MEM=512<<20
def _available_memory_bytes() -> int:
    try:
        with open("/proc/meminfo") as f:
            for line in f:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) * 1024
    except (OSError, ValueError, IndexError):
        pass
    try:
        import psutil
        return int(psutil.virtual_memory().available)
    except Exception:
        return MAX_WORKERS_MEM

MAX_WORKERS_CAP = 32  # 经验上限，按任务实测调整

def _default_num_workers() -> int:
    try:
        cpu = len(os.sched_getaffinity(0))
    except AttributeError:
        cpu = os.cpu_count() or 1
    cpu = max(1, min(cpu, MAX_WORKERS_CAP))

    per_worker_bytes = MAX_WORKERS_MEM  # 512 MiB，按 batch 峰值实测调整
    mem_budget = _available_memory_bytes()
    mem_cap = max(1, mem_budget // per_worker_bytes)

    return max(1, min(cpu, mem_cap))

class PreTokenizer:
    def __init__(self,special_tokens:list[str]):
        """
        sorted(iterable, key=..., reverse=...)：Python 内置函数，返回一个新列表，不修改原对象。
        key=len：排序依据是每个元素的长度 len(x)。这里 special_tokens 里通常是一组字符串，比如 ["<s>", "</s>", "<pad>", "<unk>", "<mask>"]。
        reverse=True：降序排列，即长度从长到短

        按照元素的长度降序排列
        """
        self.special_tokens=sorted(special_tokens,key=len,reverse=True)
        r"""
        re.escape 会把字符串中可能被正则引擎当作“元字符”的字符转义 例如：re.escape("<|im_start|>")   # '<\\|im_start\\|>'，竖线被转义成 \|
        str.join 用一个分隔符把可迭代对象中的字符串连接起来。这里分隔符是 "|"，所以结果形如：token1|token2|token3
        """
        self.special_token_pattern="|".join(re.escape(token) for token in self.special_tokens) if self.special_tokens else r"(?!)"
        
        #r"""...""" 表示原始字符串，反斜杠不会被 Python 转义，正则里的 \s、\p、\S 原样传给正则引擎。
        r"""
        re.compile 预编译。正则只编译一次，保存为 self.word_pattern，后续重复调用 findall / finditer 时不必反复解析模式
        整个模式由 6 个分支用 | 连接：分支1 | 分支2 | 分支3 | 分支4 | 分支5 | 分支6         分支1优先级最高，最先匹配
        分支 1：'(?:[sdmt]|ll|ve|re)        把 we're、don't、I'll 里的缩写当作一个整体，得到're,'t,'ll
        分支 2：?\p{L}+                     把“前导空格 + 连续字母”作为一个整体 token。
        分支 3：?\p{N}+                     和分支 2 类似，只是针对数字     但是："3.14"   → "3", ".", "14"（数字和点被分开，因为点不属于 \p{N}）
        分支 4：?[^\s\p{L}\p{N}]+           把连续标点/符号聚成一个词块。
        分支 5：\s+(?!\S)                   中间连续空白里除最后一个之外的部分单独成块，末尾空白整体单独成块。
        分支 6：\s+                         最后的兜底空白分支。任何前面分支没能匹配的空白序列都由它接手。
        """
        self.word_pattern=self.word_pattern = re.compile(
    r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""
)

    #扫描文档边界
    def scan_document_offsets(self,file:BinaryIO,pattern:bytes,buf_size:int=1<<20)->list[int]:
        """
        返回所有文档的起始偏移，末尾附加file_size.  O(1)额外内存（不算结果列表）
        """
        """
        seek(offset, whence)
        offset：偏移量，这里 0 表示“偏移 0 个字节”；
        whence：参照点，决定从哪儿开始偏移。   whence 有三个标准常量,默认是 os.SEEK_SET:os.SEEK_SET(文件开头) os.SEEK_CUR(当前指针位置) os.SEEK_END(文件末尾)
        seek 返回新的绝对位置（字节数）
        """
        file_size=file.seek(0,os.SEEK_END)
        file.seek(0)

        """
        定义滑动窗口的大小
        pattern:要查的字节序列（分隔符）
        plen:分隔符的字节长度
        carry:每一次读取新数据块时，需要从上一个数据块的末尾“借用”并拼接到当前块开头的字节数量
        pos:文件指针相对起点的偏移
        """
        plen=len(pattern)
        offsets=[0]
        carry=b""
        pos=0

        while pos<file_size:
            chunk=file.read(min(buf_size,file_size-pos))
            if not chunk:
                break
            combined=carry+chunk
            base=pos-len(carry)
            idx=0
            while True:
                found=combined.find(pattern,idx)
                if found ==-1:
                    break
                abs_pos=base+found
                doc_start=abs_pos+plen  #边界取分额符之后，每块从正文开始
                if doc_start <file_size:
                    offsets.append(doc_start)
                idx=found+plen
            
            carry=combined[-(plen-1):] if plen>1 else b""
            pos+=len(chunk)

        if offsets[-1]!=file_size:
            offsets.append(file_size)
        return offsets

    #按字节分组
    def make_bathes(self,doc_offsets:list[int],target_batch_bytes:int)->list[tuple[int,int]]:
        """
        贪心把文档装进batch,使每batch字节数≈target_batch_bytes
        """
        batches=[]
        start=0
        n=len(doc_offsets)
        for i in range(n-1):
            if doc_offsets[i+1]-doc_offsets[start] >= target_batch_bytes:
                batches.append((start,i+1))
                start=i+1
        if start<n-1:
            batches.append((start,n-1))
        return batches

    #结合函数scan_document_offsets，make_bathes
    #扫描分批
    def _plan_batches(
            self,input_path,num_workers,oversubscribe,min_batch_bytes
    ):
        with open(input_path,"rb")as f:
            file_size=f.seek(0,os.SEEK_END)
            f.seek(0)
            offsets=self.scan_document_offsets(f,"<|endoftext|>".encode('utf-8'))
        #每个worker每次处理读入的字节数
        target=min(max(file_size//(num_workers*oversubscribe),min_batch_bytes),MAX_WORKERS_MEM//2)
        batches=self.make_bathes(offsets,target)
        return offsets,batches,file_size
    
    def _read_batch(self,input_path:str,doc_offsets:list[int],start_idx:int,end_idx:int):
        start=doc_offsets[start_idx]
        end=doc_offsets[end_idx]
        with open(input_path,"rb")as f:
            f.seek(start)
            raw=f.read(end-start)

        try:
            text = raw.decode("utf-8", errors="strict")
        except UnicodeDecodeError as e:
            logger.error("decode failed: %s offset=[%d,%d) err=%s", input_path, start, end, e)
            raise
        text=text.replace("\r\n","\n").replace("\r","\n")

        docs=re.split(self.special_token_pattern,text)

        return [d for d in docs if d]

    def build_word_frequency(self, docs: list[str],word_freq:Optional[Counter]=None) -> Counter:
        """构建词频字典;传入word_freq则原地累加"""
        #“字节形态”的最终计数器，是 BPE 训练算法真正需要的输入格式
        if word_freq is None:
            word_freq = Counter()
        #“文本形态”的临时计数器，用于在 Python 字符串层面进行高效的正则匹配和更新
        str_freq = Counter()
        
        for doc in docs:
            if not doc:
                # 跳过空字符串
                continue
            # 收集doc中所有单词
            # 在正则表达式中，group(0) 特指整个模式（Pattern）匹配到的全部内容
            #finditer：返回一个迭代器，逐个产出匹配对象
            #用生成器，不创建中间list。
            # Counter.update 接受任意 iterable，边迭代边计数，不需要中间 list。
            str_freq.update(w.group(0) for w in self.word_pattern.finditer(doc))

        # 将字符串词频转换为字节词频
        #str_freq{" Hello": 150, "world": 200, "你好": 50}
        for word, freq in str_freq.items():
            word_freq[word.encode('utf-8')] += freq

        return word_freq
    
    def compute_word_frequency(
            self,
            input_path:str,
            *,                       #之后的所有参数只能按关键字传入，不能按位置传。
            num_workers:int=None,    #num_workers 的默认值应在函数体内计算
            oversubscribe:int=3,     # 块数 = workers × oversubscribe（缓解负载不均）
            min_batch_bytes:int=16<<20,   # 每 batch 至少 16 MB（防启动开销占大头）
            show_progress:bool=True,
    )->Counter:
        """
        扫一遍文件拿文档边界 → 按字节分批 → map-reduce 统计词频。
        串行/并行结果完全一致（Counter 合并是加法）。
        """
        num_workers=_default_num_workers()
        offsets,batches,file_size=self._plan_batches(
            input_path,num_workers=num_workers,oversubscribe=oversubscribe,min_batch_bytes=min_batch_bytes
        )

        word_freq=Counter()
        #串行：小文件 / 单核 / 只有一批 → 直接顺序跑，省进程启动开销
        if num_workers<=1 or len(batches)<=1:
            for start_idx,end_idx in batches:
                docs=self._read_batch(input_path,offsets,start_idx,end_idx)
                self.build_word_frequency(docs,word_freq)
            return word_freq

        #并行map-reduce
        with ProcessPoolExecutor(max_workers=num_workers) as ex:
            futs=[
                ex.submit(_count_batch_worker,(input_path,offsets,start_idx,end_idx,self))
                for start_idx,end_idx in batches
            ]
            #按"完成顺序"迭代 
            it=as_completed(futs)
            if show_progress:
                it=tqdm(it,total=len(futs),desc="统计词频")
            for fut in it:
                word_freq.update(fut.result())
        return word_freq

    def pretokenize(self, text: str) -> list[bytes]:
        """
        将输入文本预分词，包括常规token和特殊token
        
        Args:
            text: 输入文本
        
        Returns:
            预分词结果bytes列表
        """
        # 首先按特殊token进行分割，但保留特殊token
        parts = re.split(f'({self.special_token_pattern})', text)
        
        result = []
        
        for part in parts:
            if part in self.special_tokens:
                # 特殊token直接放入
                result.append(part.encode('utf-8'))
            elif part:  # 跳过空字符串
                # 对普通文本使用word_pattern进行分词
                tokens = [match.group(0).encode('utf-8') for match in self.word_pattern.finditer(part)]
                result.extend(tokens)
        
        return result
    
    def pretokenize_iter(self, texts: Iterable[str]) -> Iterator[bytes]:
        """
        将输入的可迭代字符串对象预分词，并以迭代器形式返回词元
        
        Args:
            texts: 可迭代的字符串对象（例如文件句柄或字符串列表）
        
        Returns:
            生成预分词结果bytes的迭代器
        """
        for text in texts:
            # 首先按特殊token进行分割，但保留特殊token
            parts = re.split(f'({self.special_token_pattern})', text)
            
            for part in parts:
                if part in self.special_tokens:
                    # 特殊token直接生成
                    yield part.encode('utf-8')
                elif part:  # 跳过空字符串
                    # 对普通文本使用word_pattern进行分词并生成
                    for match in self.word_pattern.finditer(part):
                        yield match.group(0).encode('utf-8')
