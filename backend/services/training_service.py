from backend.services.recommender_service import recommender_service

class TrainingService:
    def run_training(self):
        recommender_service.train_models()
        return {
            "status": "success",
            "message": "Models training completed successfully."
        }

training_service = TrainingService()
