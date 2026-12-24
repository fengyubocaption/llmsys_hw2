import random
import embeddings
from datasets import load_dataset

import sys
sys.path.append('../')
import minitorch


# 如果使用 CPU 运行，请将这里改为 "SimpleOps"。
backend_name = "CudaKernelOps"

if backend_name == "CudaKernelOps":
    from minitorch.cuda_kernel_ops import CudaKernelOps
    BACKEND = minitorch.TensorBackend(CudaKernelOps)
elif backend_name == "SimpleOps":
    from minitorch import SimpleOps
    BACKEND = minitorch.TensorBackend(SimpleOps)

BATCH = 10


def RParam(*shape):
    r = 0.1 * (minitorch.rand(shape, backend=BACKEND) - 0.5)
    return minitorch.Parameter(r)

def binary_cross_entropy_loss(out, y):
    """
    二元交叉熵损失（BCE）
    
    out：神经网络的输出，已经过最后一层 sigmoid 归一化，形状为 (batch_size,)。
    y：真实标签（0 或 1），形状为 (batch_size,)。
    """

    # BEGIN HW2_3
    # out 已经是正类概率，直接计算正负两类的对数概率。
    ones = minitorch.ones(y.shape, backend=out.backend)
    log_probs = y * out.log() + (ones - y) * (ones - out).log()
    return -log_probs.mean()
    # END HW2_3

class Linear(minitorch.Module):
    def __init__(self, in_size, out_size):
        super().__init__()
        
        # BEGIN HW2_2
        self.weights = RParam(in_size, out_size)
        self.bias = RParam(out_size)
        self.out_size = out_size
        # END HW2_2

    def forward(self, x):
        
        batch, in_size = x.shape
        
        # BEGIN HW2_2
        # 从 Parameter 中取出权重张量，偏置沿批次维度广播。
        weights = self.weights.value.view(in_size, self.out_size)
        out = x.view(batch, in_size) @ weights
        return out.view(batch, self.out_size) + self.bias.value
        # END HW2_2
        
        

class Network(minitorch.Module):
    """
    实现一个多层感知机（MLP），用于 SST-2 数据集上的句子情感分类。

    模型按以下步骤处理输入：

    1. 沿句子长度维度取平均值。
    2. 用线性层将特征映射到 hidden_dim 维，再依次应用 ReLU 和 Dropout。
    3. 用线性层将输出映射到 C 维（C 为类别数）。
    4. 应用 sigmoid 激活函数。
    """

    def __init__(
        self,
        embedding_dim=50,
        hidden_dim=32,
        dropout_prob=0.5,
    ):
        super().__init__()
        
        self.embedding_dim = embedding_dim
        self.dropout_prob = dropout_prob
                
        # BEGIN HW2_2
        self.linear1 = Linear(embedding_dim, hidden_dim)
        self.linear2 = Linear(hidden_dim, 1)
        # END HW2_2
        
        

    def forward(self, embeddings):
        """
        词嵌入张量的形状为 [批大小 × 句子长度 × 词嵌入维度]。
        """
    
        # BEGIN HW2_2
        batch = embeddings.shape[0]
        # 沿句子长度维度取平均，每个句子得到一个词向量的均值。
        sentences = embeddings.mean(dim=1).view(batch, self.embedding_dim)
        hidden = self.linear1(sentences).relu()
        hidden = minitorch.nn.dropout(hidden, self.dropout_prob, ignore=not self.training)
        # 每个句子输出一个正类概率。
        return self.linear2(hidden).sigmoid().view(batch)
        # END HW2_2


# 模型评估辅助函数
def get_predictions_array(y_true, model_output):
    predictions_array = []
    model_output = model_output.view(model_output.shape[0])
    
    for j in range(model_output.shape[0]):
        true_label = y_true[j]
        logit = model_output[j]
        if logit > 0.5:
            predicted_label = 1.0
        else:
            predicted_label = 0
        predictions_array.append((true_label, predicted_label, logit))
    return predictions_array


def get_accuracy(predictions_array):
    correct = 0
    for (y_true, y_pred, logit) in predictions_array:
        if y_true == y_pred:
            correct += 1
    return correct / len(predictions_array)


best_val = 0.0


def default_log_fn(
    epoch,
    train_loss,
    train_accuracy,
    validation_predictions,
    validation_accuracy,
):
    global best_val
    best_val = (
        best_val if best_val > validation_accuracy[-1] else validation_accuracy[-1]
    )
    print(f"Epoch {epoch}, loss {train_loss}, train accuracy: {train_accuracy[-1]:.2%}")
    if len(validation_predictions) > 0:
        print(f"Validation accuracy: {validation_accuracy[-1]:.2%}")
        print(f"Best Valid accuracy: {best_val:.2%}")


class SentenceSentimentTrain:
    '''
        用于句子情感分类的训练器类。
    '''
    def __init__(self):
        self.model = Network()

    def train(
        self,
        data_train,
        learning_rate,
        batch_size=BATCH,
        max_epochs=500,
        data_val=None,
        log_fn=default_log_fn,
    ):
        model = self.model
        (X_train, y_train) = data_train
        n_training_samples = len(X_train)
        optim = minitorch.Adam(self.model.parameters(), learning_rate)
        losses = []
        train_accuracy = []
        validation_accuracy = []
        for epoch in range(1, max_epochs + 1):
            total_loss = 0.0
            n_batches = 0
            
            model.train()
            train_predictions = []
            batch_size = min(batch_size, n_training_samples)
            
            for batch_num, example_num in enumerate(
                range(0, n_training_samples, batch_size)
            ):
                out=None
                
                # BEGIN HW2_3
                # 切片会保留最后一个不足 batch_size 的批次。
                end = example_num + batch_size
                x = minitorch.tensor(X_train[example_num:end], backend=BACKEND)
                y = minitorch.tensor(y_train[example_num:end], backend=BACKEND)

                # 叶节点会累加梯度，每个批次开始前先清零。
                optim.zero_grad()
                out = model(x)
                loss = binary_cross_entropy_loss(out, y)
                loss.backward()
                optim.step()
                # END HW2_3
                
                
                # 保存训练结果
                train_predictions += get_predictions_array(y, out)
                total_loss += loss[0]
                n_batches += 1
        
            # 每轮训练结束后，在验证集上评估模型。
            validation_predictions = []
            if data_val is not None:
                (X_val, y_val) = data_val
                model.eval()
                
                # BEGIN HW2_3
                # 验证时只做前向传播，不更新模型参数。
                x = minitorch.tensor(X_val, backend=BACKEND)
                y = minitorch.tensor(y_val, backend=BACKEND)
                out = model(x)
                validation_predictions.extend(get_predictions_array(y, out))
                validation_accuracy.append(get_accuracy(validation_predictions))
                # END HW2_3
                
                model.train()

            train_accuracy.append(get_accuracy(train_predictions))
            losses.append(total_loss/n_batches)
            log_fn(
                epoch,
                total_loss/n_batches,
                train_accuracy,
                validation_predictions,
                validation_accuracy,
            )
        

def encode_sentences(
    dataset, N, max_sentence_len, embeddings_lookup, unk_embedding, unks
):
    Xs = []
    ys = []
    for sentence in dataset["sentence"][:N]:
        # 用零将句子补齐到最大句长，便于批量处理。
        sentence_embedding = [[0] * embeddings_lookup.d_emb] * max_sentence_len
        for i, w in enumerate(sentence.split()):
            sentence_embedding[i] = [0] * embeddings_lookup.d_emb
            if w in embeddings_lookup:
                sentence_embedding[i][:] = embeddings_lookup.emb(w)
            else:
                # 为未知词使用随机词向量。
                unks.add(w)
                sentence_embedding[i][:] = unk_embedding
        Xs.append(sentence_embedding)

    # 加载标签
    ys = dataset["label"][:N]
    return Xs, ys


def encode_sentiment_data(dataset, pretrained_embeddings, N_train, N_val=0):

    # 确定最大句长，用于补齐句子。
    max_sentence_len = 0
    for sentence in list(dataset["train"]["sentence"]) + list(dataset["validation"]["sentence"]):
        max_sentence_len = max(max_sentence_len, len(sentence.split()))

    unks = set()
    unk_embedding = [
        0.1 * (random.random() - 0.5) for i in range(pretrained_embeddings.d_emb)
    ]
    X_train, y_train = encode_sentences(
        dataset["train"],
        N_train,
        max_sentence_len,
        pretrained_embeddings,
        unk_embedding,
        unks,
    )
    X_val, y_val = encode_sentences(
        dataset["validation"],
        N_val,
        max_sentence_len,
        pretrained_embeddings,
        unk_embedding,
        unks,
    )
    print(f"missing pre-trained embedding for {len(unks)} unknown words")

    return (X_train, y_train), (X_val, y_val)


if __name__ == "__main__":
    train_size = 450
    validation_size = 100
    learning_rate = 0.025
    max_epochs = 250
    embedding_dim = 50

    (X_train, y_train), (X_val, y_val) = encode_sentiment_data(
        load_dataset("nyu-mll/glue", "sst2"),
        embeddings.GloveEmbedding("wikipedia_gigaword", d_emb=embedding_dim, show_progress=True),
        train_size,
        validation_size,
    )
    model_trainer = SentenceSentimentTrain()
    model_trainer.train(
        (X_train, y_train),
        learning_rate,
        max_epochs=max_epochs,
        data_val=(X_val, y_val),
    )
