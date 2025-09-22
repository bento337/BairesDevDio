# 📌 Transfer Learning - Cats vs Dogs 🐱🐶  

## 📖 Objetivo  
Este projeto aplica **Transfer Learning** para classificar imagens de duas classes (gatos e cachorros) usando **TensorFlow/Keras** no Google Colab.  

## 🛠️ Tecnologias  
- Python 3  
- TensorFlow / Keras  
- scikit-learn (para métricas)  
- Google Colab (GPU ativada)  

## 📂 Estrutura do Projeto  
```
transfer-learning-project/
├─ notebook.ipynb         # Notebook com código completo
├─ README.md              # Este arquivo
├─ requirements.txt       # Dependências (TensorFlow, scikit-learn, matplotlib)
├─ images/                # Prints de resultados (acurácia, matriz de confusão, etc.)
└─ models/                # (opcional) salvar pesos treinados
```

## 📊 Dataset  
Dataset utilizado: **Cats vs Dogs filtrado** do TensorFlow  
🔗 https://storage.googleapis.com/mledu-datasets/cats_and_dogs_filtered.zip  

## 🚀 Como Rodar no Colab  
1. Abra o Google Colab.  
2. Crie um notebook novo e cole o conteúdo de `notebook.py` (ou converta para .ipynb).  
3. Vá em Runtime → Change runtime type → GPU.  
4. Execute célula por célula.  

## 📈 Resultados  
- Acurácia inicial: ~85%  
- Acurácia após fine-tuning: ~90%+  

## 💾 Salvando o Modelo  
```
model.save('cats_vs_dogs_saved_model')
```

## 🔗 Referências  
- [TensorFlow Transfer Learning Tutorial](https://www.tensorflow.org/tutorials/images/transfer_learning)
