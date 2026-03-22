import h5py
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt
from tensorflow.keras.models import Model
from tensorflow.keras.layers import (Input, Dense, BatchNormalization, Activation, Dropout, 
                                     Conv1D, AveragePooling1D, Flatten, Add, Multiply, 
                                     GlobalAveragePooling1D, Reshape)
from tensorflow.keras.optimizers import Adam, RMSprop
from tensorflow.keras.utils import to_categorical
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
import gc

# =====================================================================
# 1. ԿԱՐԳԱՎՈՐՈՒՄՆԵՐ ԵՎ ՏՎՅԱԼՆԵՐԻ ԲԵՌՆՈՒՄ
# =====================================================================
FILE_PATH = "ASCAD.h5"  # Փոխիր սա քո ֆայլի իրական ճանապարհով
NB_EPOCHS = 30
BATCH_SIZE = 256
NB_ATTACK_TRACES = 2000

# AES S-box
sbox = np.array([
    0x63, 0x7c, 0x77, 0x7b, 0xf2, 0x6b, 0x6f, 0xc5, 0x30, 0x01, 0x67, 0x2b, 0xfe, 0xd7, 0xab, 0x76,
    0xca, 0x82, 0xc9, 0x7d, 0xfa, 0x59, 0x47, 0xf0, 0xad, 0xd4, 0xa2, 0xaf, 0x9c, 0xa4, 0x72, 0xc0,
    0xb7, 0xfd, 0x93, 0x26, 0x36, 0x3f, 0xf7, 0xcc, 0x34, 0xa5, 0xe5, 0xf1, 0x71, 0xd8, 0x31, 0x15,
    0x04, 0xc7, 0x23, 0xc3, 0x18, 0x96, 0x05, 0x9a, 0x07, 0x12, 0x80, 0xe2, 0xeb, 0x27, 0xb2, 0x75,
    0x09, 0x83, 0x2c, 0x1a, 0x1b, 0x6e, 0x5a, 0xa0, 0x52, 0x3b, 0xd6, 0xb3, 0x29, 0xe3, 0x2f, 0x84,
    0x53, 0xd1, 0x00, 0xed, 0x20, 0xfc, 0xb1, 0x5b, 0x6a, 0xcb, 0xbe, 0x39, 0x4a, 0x4c, 0x58, 0xcf,
    0xd0, 0xef, 0xaa, 0xfb, 0x43, 0x4d, 0x33, 0x85, 0x45, 0xf9, 0x02, 0x7f, 0x50, 0x3c, 0x9f, 0xa8,
    0x51, 0xa3, 0x40, 0x8f, 0x92, 0x9d, 0x38, 0xf5, 0xbc, 0xb6, 0xda, 0x21, 0x10, 0xff, 0xf3, 0xd2,
    0xcd, 0x0c, 0x13, 0xec, 0x5f, 0x97, 0x44, 0x17, 0xc4, 0xa7, 0x7e, 0x3d, 0x64, 0x5d, 0x19, 0x73,
    0x60, 0x81, 0x4f, 0xdc, 0x22, 0x2a, 0x90, 0x88, 0x46, 0xee, 0xb8, 0x14, 0xde, 0x5e, 0x0b, 0xdb,
    0xe0, 0x32, 0x3a, 0x0a, 0x49, 0x06, 0x24, 0x5c, 0xc2, 0xd3, 0xac, 0x62, 0x91, 0x95, 0xe4, 0x79,
    0xe7, 0xc8, 0x37, 0x6d, 0x8d, 0xd5, 0x4e, 0xa9, 0x6c, 0x56, 0xf4, 0xea, 0x65, 0x7a, 0xae, 0x08,
    0xba, 0x78, 0x25, 0x2e, 0x1c, 0xa6, 0xb4, 0xc6, 0xe8, 0xdd, 0x74, 0x1f, 0x4b, 0xbd, 0x8b, 0x8a,
    0x70, 0x3e, 0xb5, 0x66, 0x48, 0x03, 0xf6, 0x0e, 0x61, 0x35, 0x57, 0xb9, 0x86, 0xc1, 0x1d, 0x9e,
    0xe1, 0xf8, 0x98, 0x11, 0x69, 0xd9, 0x8e, 0x94, 0x9b, 0x1e, 0x87, 0xe9, 0xce, 0x55, 0x28, 0xdf,
    0x8c, 0xa1, 0x89, 0x0d, 0xbf, 0xe6, 0x42, 0x68, 0x41, 0x99, 0x2d, 0x0f, 0xb0, 0x54, 0xbb, 0x16
])

def load_data(path):
    print("[*] Բեռնվում են տվյալները...")
    with h5py.File(path, "r") as f:
        x_train = np.array(f['Profiling_traces/traces'], dtype=np.float32)
        y_train = np.array(f['Profiling_traces/labels'])
        x_attack = np.array(f['Attack_traces/traces'], dtype=np.float32)
        metadata = f['Attack_traces/metadata']
        real_key = metadata['key'][:, 2] # Ընդունում ենք 3-րդ բայթը
        plaintext = metadata['plaintext'][:, 2]
        return x_train, y_train, x_attack, real_key, plaintext

x_train, y_train, x_attack, real_key, plaintext = load_data(FILE_PATH)

scaler = StandardScaler()
x_train = scaler.fit_transform(x_train)
x_attack = scaler.transform(x_attack)

x_train_cnn = x_train.reshape((x_train.shape[0], x_train.shape[1], 1))
x_attack_cnn = x_attack.reshape((x_attack.shape[0], x_attack.shape[1], 1))
y_train_one_hot = to_categorical(y_train, num_classes=256)

# =====================================================================
# 2. ՖՈՒՆԿՑԻԱՆԵՐ ԵՎ ՄՈԴԵԼՆԵՐԻ ՃԱՐՏԱՐԱՊԵՏՈՒԹՅՈՒՆՆԵՐ (9 ՀԱՏ)
# =====================================================================

def sparse_focal_loss(gamma=2.0, alpha=0.25):
    def focal_loss_fixed(y_true, y_pred):
        y_true = tf.cast(tf.reshape(y_true, [-1]), tf.int32)
        y_true_one_hot = tf.cast(tf.one_hot(y_true, depth=256), tf.float32)
        y_pred = tf.clip_by_value(y_pred, tf.keras.backend.epsilon(), 1. - tf.keras.backend.epsilon())
        loss = alpha * y_true_one_hot * tf.math.pow((1 - y_pred), gamma) * -tf.math.log(y_pred)
        return tf.math.reduce_sum(loss, axis=-1)
    return focal_loss_fixed

# 1. Basic MLP
def create_basic_mlp(input_dim):
    inputs = Input(shape=(input_dim,))
    x = Dense(200, activation='relu')(inputs)
    x = Dense(200, activation='relu')(x)
    outputs = Dense(256, activation='softmax')(x)
    model = Model(inputs, outputs)
    model.compile(loss='sparse_categorical_crossentropy', optimizer=RMSprop(1e-4), metrics=['accuracy'])
    return model

# 2. Deep MLP
def create_deep_mlp(input_dim):
    inputs = Input(shape=(input_dim,))
    x = Dense(400, activation='relu')(inputs)
    x = Dropout(0.2)(x)
    x = Dense(400, activation='relu')(x)
    x = Dropout(0.2)(x)
    x = Dense(400, activation='relu')(x)
    outputs = Dense(256, activation='softmax')(x)
    model = Model(inputs, outputs)
    model.compile(loss='sparse_categorical_crossentropy', optimizer=RMSprop(1e-4), metrics=['accuracy'])
    return model

# 3. Standard CNN
def create_standard_cnn(input_dim):
    inputs = Input(shape=(input_dim, 1))
    x = Conv1D(64, 11, strides=2, padding='same', activation='relu')(inputs)
    x = AveragePooling1D(2)(x)
    x = Conv1D(128, 11, strides=2, padding='same', activation='relu')(x)
    x = AveragePooling1D(2)(x)
    x = Flatten()(x)
    x = Dense(512, activation='relu')(x)
    outputs = Dense(256, activation='softmax')(x)
    model = Model(inputs, outputs)
    model.compile(loss='sparse_categorical_crossentropy', optimizer=RMSprop(1e-4), metrics=['accuracy'])
    return model

# 4. Optimized CNN (Zaid)
def create_zaid_cnn(input_dim):
    inputs = Input(shape=(input_dim, 1))
    x = Conv1D(8, 1, padding='same', activation='selu')(inputs)
    x = AveragePooling1D(2, strides=2)(x)
    x = Flatten()(x)
    x = Dense(128, activation='selu')(x)
    outputs = Dense(256, activation='softmax')(x)
    model = Model(inputs, outputs)
    model.compile(loss='sparse_categorical_crossentropy', optimizer=Adam(1e-3), metrics=['accuracy'])
    return model

# 5. VGG-like CNN
def create_vgg_cnn(input_dim):
    inputs = Input(shape=(input_dim, 1))
    x = Conv1D(16, 3, padding='same', activation='relu')(inputs)
    x = Conv1D(16, 3, padding='same', activation='relu')(x)
    x = AveragePooling1D(2)(x)
    x = Conv1D(32, 3, padding='same', activation='relu')(x)
    x = Conv1D(32, 3, padding='same', activation='relu')(x)
    x = AveragePooling1D(2)(x)
    x = Flatten()(x)
    x = Dense(256, activation='relu')(x)
    outputs = Dense(256, activation='softmax')(x)
    model = Model(inputs, outputs)
    model.compile(loss='sparse_categorical_crossentropy', optimizer=RMSprop(1e-4), metrics=['accuracy'])
    return model

# 7. Attention CNN (Record)
def create_attention_cnn(input_dim):
    inputs = Input(shape=(input_dim, 1))
    x = Conv1D(32, 11, padding='same', activation='relu')(inputs)
    x = AveragePooling1D(2)(x)
    # Squeeze-and-Excitation (Attention) block
    se = GlobalAveragePooling1D()(x)
    se = Dense(32 // 4, activation='relu')(se)
    se = Dense(32, activation='sigmoid')(se)
    se = Reshape((1, 32))(se)
    x = Multiply()([x, se])
    x = Flatten()(x)
    x = Dense(256, activation='relu')(x)
    outputs = Dense(256, activation='softmax')(x)
    model = Model(inputs, outputs)
    model.compile(loss='sparse_categorical_crossentropy', optimizer=Adam(1e-3), metrics=['accuracy'])
    return model

# 8. ResNet-SCA
def create_resnet_sca(input_dim):
    inputs = Input(shape=(input_dim, 1))
    x = Conv1D(32, 11, padding='same', activation='relu')(inputs)
    shortcut = Conv1D(32, 1, padding='same')(x)
    x = Conv1D(32, 11, padding='same', activation='relu')(x)
    x = Add()([x, shortcut])
    x = Activation('relu')(x)
    x = GlobalAveragePooling1D()(x)
    x = Dense(256, activation='relu')(x)
    outputs = Dense(256, activation='softmax')(x)
    model = Model(inputs, outputs)
    model.compile(loss='sparse_categorical_crossentropy', optimizer=Adam(1e-3), metrics=['accuracy'])
    return model

# 9. 1D-ResNet Ensemble (կստեղծվի ցիկլի մեջ)

# =====================================================================
# 3. GUESSING ENTROPY (GE) ՀԱՇՎԱՐԿ
# =====================================================================
def calculate_ge(preds, real_k, plaintexts, num_traces):
    key_log_probs = np.zeros(256)
    ge_results = []
    for i in range(num_traces):
        for k in range(256):
            hyp_sbox = sbox[plaintexts[i] ^ k]
            key_log_probs[k] += np.log(preds[i][hyp_sbox] + 1e-36)
        rank = list(np.argsort(key_log_probs)[::-1]).index(real_k[i])
        ge_results.append(rank)
    return ge_results

# =====================================================================
# 4. ԳԼԽԱՎՈՐ ՄԱՐԶՄԱՆ ԵՎ ԳՆԱՀԱՏՄԱՆ ԲԼՈԿ (MAIN)
# =====================================================================
if __name__ == "__main__":
    results = {}

    # --- ԽՄԲԱՎՈՐՈՒՄ ԵՆՔ DL ՄՈԴԵԼՆԵՐԸ ---
    dl_models = {
        "1. Basic MLP": (create_basic_mlp, x_train, x_attack),
        "2. Deep MLP": (create_deep_mlp, x_train, x_attack),
        "3. Standard CNN": (create_standard_cnn, x_train_cnn, x_attack_cnn),
        "4. Optimized CNN (Zaid)": (create_zaid_cnn, x_train_cnn, x_attack_cnn),
        "5. VGG-like CNN": (create_vgg_cnn, x_train_cnn, x_attack_cnn),
        "7. Attention CNN (Record)": (create_attention_cnn, x_train_cnn, x_attack_cnn),
        "8. ResNet-SCA": (create_resnet_sca, x_train_cnn, x_attack_cnn)
    }

    # Մարզում ենք DL մոդելները
    for name, (model_func, d_train, d_attack) in dl_models.items():
        print(f"\n[>>>] Մարզվում է {name}...")
        model = model_func(x_train.shape[1])
        model.fit(d_train, y_train, epochs=NB_EPOCHS, batch_size=BATCH_SIZE, validation_split=0.1, verbose=0)
        preds = model.predict(d_attack[:NB_ATTACK_TRACES], verbose=0)
        results[name] = calculate_ge(preds, real_key, plaintext, NB_ATTACK_TRACES)
        
        tf.keras.backend.clear_session()
        gc.collect()

    # 6. Random Forest (ML Baseline)
    print("\n[>>>] Մարզվում է 6. Random Forest...")
    rf = RandomForestClassifier(n_estimators=100, max_depth=15, n_jobs=-1)
    rf.fit(x_train[:20000], y_train[:20000]) # Sub-sampled որ RAM-ը չպայթի
    rf_preds = rf.predict_proba(x_attack[:NB_ATTACK_TRACES])
    results["6. Random Forest"] = calculate_ge(rf_preds, real_key, plaintext, NB_ATTACK_TRACES)

    # 9. 1D-ResNet Ensemble + Sparse Focal Loss
    print("\n[>>>] Մարզվում է 9. 1D-ResNet Ensemble (3 մոդել)...")
    ensemble_preds = np.zeros((NB_ATTACK_TRACES, 256))
    for i in range(3):
        print(f"      Մաս {i+1}/3 ...")
        model = create_resnet_sca(x_train.shape[1])
        # Օգտագործում ենք հատուկ Focal Loss-ը
        model.compile(loss=sparse_focal_loss(gamma=2.0, alpha=0.25), optimizer=Adam(1e-3), metrics=['accuracy'])
        model.fit(x_train_cnn, y_train, epochs=NB_EPOCHS, batch_size=BATCH_SIZE, verbose=0)
        pred = model.predict(x_attack_cnn[:NB_ATTACK_TRACES], verbose=0)
        ensemble_preds += np.log(pred + 1e-36)
        
        tf.keras.backend.clear_session()
        gc.collect()
    
    ensemble_probs = np.exp(ensemble_preds) / np.sum(np.exp(ensemble_preds), axis=1, keepdims=True)
    results["9. 1D-ResNet Ensemble (Focal)"] = calculate_ge(ensemble_probs, real_key, plaintext, NB_ATTACK_TRACES)

    # =====================================================================
    # 5. ԱՐԴՅՈՒՆՔՆԵՐԻ ԳՐԱՖԻԿԱԿԱՆ ՊԱՏԿԵՐՈՒՄ
    # =====================================================================
    plt.figure(figsize=(14, 8))
    
    # Գույների ընտրություն 9 մոդելի համար
    colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd', '#8c564b', '#e377c2', '#7f7f7f', '#bcbd22']
    
    for (name, ge), color in zip(sorted(results.items()), colors):
        linewidth = 3 if "Ensemble" in name else 1.5
        plt.plot(ge, label=name, color=color, linewidth=linewidth, alpha=0.85)

    plt.axhline(y=0, color='black', linestyle='--', linewidth=2, label='Rank 0 (Բանալին գտնված է)')
    plt.title("ASCAD Benchmark: 9 Մոդելների Համեմատություն (Guessing Entropy)", fontsize=16, fontweight='bold')
    plt.xlabel("Հարձակման Գրաֆիկների Քանակը (Traces)", fontsize=12)
    plt.ylabel("Իրական Բանալու Դիրքը (Rank)", fontsize=12)
    plt.ylim([-5, 256])
    plt.xlim([0, NB_ATTACK_TRACES])
    plt.legend(loc='upper right', fontsize=10, ncol=2)
    plt.grid(True, which='both', linestyle=':', linewidth=1)
    
    # Պահպանում և ցուցադրում
    plt.tight_layout()
    plt.savefig('SCA_9_Models_Benchmark.png', dpi=300)
    print("\n[V] Շնորհավորում եմ: Բոլոր 9 մոդելները հաջողությամբ գնահատվեցին:")
    plt.show()