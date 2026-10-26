import sys
import json

# Forzar salida en UTF-8 para consola de Windows
if sys.stdout.encoding != 'utf-8':
    sys.stdout.reconfigure(encoding='utf-8')

from app.ml.trainer import trainer
from app.ml.model_manager import model_manager

def run_test():
    print("==========================================================")
    print("      PRUEBA DE ENTRENAMIENTO - SCIKIT-LEARN (APF3)      ")
    print("==========================================================")
    
    # 1. Ejecutar entrenamiento
    pipeline, metrics = trainer.train()
    
    print("\n[OK] Pipeline TF-IDF + Regresion Logistica entrenado con exito.")
    print(f"-> Muestras procesadas: {metrics['total_samples']}")
    print(f"-> Muestras entrenamiento: {metrics['train_samples']}")
    print(f"-> Muestras evaluacion (test): {metrics['test_samples']}")
    print(f"-> Exactitud (Accuracy): {metrics['accuracy'] * 100:.2f}%")
    print(f"-> Recall de 'intencion_compra': {metrics['recall_intencion_compra'] * 100:.2f}%")
    print(f"-> Clases identificadas: {metrics['classes']}")
    
    print("\n--- MATRIZ DE CONFUSION ---")
    print(json.dumps(metrics['confusion_matrix'], indent=2))
    
    print("\n--- REPORTE DE CLASIFICACION (PRECISION, RECALL, F1) ---")
    print(json.dumps(metrics['classification_report'], indent=2))
    
    # 2. Pruebas de inferencia en tiempo real
    print("\n==========================================================")
    print("           PRUEBAS DE INFERENCIA EN TIEMPO REAL           ")
    print("==========================================================")
    test_phrases = [
        "holaaa buenas noches chicas",
        "precio del top monica en talla M?",
        "separame 2 en negro talla S",
        "tienen envio a san juan de lurigancho?",
        "me llevo el vestido blanco separamelo ya",
        "❤️❤️❤️🔥🔥🔥",
        "a cuanto lo dejas el pantalon cargo?",
        "yo la quiero en talla M por favor",
        "jajaja que risa",
        "amiga tienes cuenta bcp para transferir?"
    ]
    
    for phrase in test_phrases:
        res = model_manager.predict(phrase)
        intent = res['intent']
        conf = res['confidence'] * 100
        print(f"Comentario: \"{phrase}\"")
        print(f"  -> Intencion: [{intent}] (Confianza: {conf:.1f}%)")
        print(f"  -> Probabilidades: {res['probabilities']}\n")

if __name__ == "__main__":
    run_test()
