from detector.ml_model.predictor_binary import predict_face

result = predict_face(
    "binary_processed_dataset/test/real/22__kitchen_still_00015.jpg"
)

print(result)