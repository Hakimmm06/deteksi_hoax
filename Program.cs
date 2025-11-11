using Microsoft.ML;
using Microsoft.ML.Data;
using System;
using System.IO;

// **********************************************
// 1. Definisikan Kelas Skema Data UTAMA (Input File CSV)
// **********************************************
public class BeritaData
{
    [LoadColumn(0)]
    public string? kategori { get; set; } 

    [LoadColumn(1)]
    public string? berita { get; set; } 
}

// **********************************************
// 2. Kelas Skema untuk Custom Mapping
// **********************************************
public class LabelMappingInput
{
    public string? kategori { get; set; }
}

public class LabelMappingOutput
{
    [ColumnName("Label")]
    public bool Label { get; set; }
}

// **********************************************
// 3. Kelas Skema Output Prediksi
// **********************************************
public class BeritaPrediction
{
    [ColumnName("PredictedLabel")]
    public bool PredictedLabel { get; set; }

    public float Probability { get; set; }

    public float Score { get; set; }
}

// **********************************************
// 4. Kelas Static untuk Logika Pemetaan Boolean
// **********************************************
public static class LabelMapper
{
    public static void Map(LabelMappingInput input, LabelMappingOutput output)
    {
        output.Label = input.kategori!.Equals("valid", StringComparison.OrdinalIgnoreCase);
    }
}


class Program
{
    private static readonly string DataPath = "berita_HOAX_indonesia.csv";
    private static readonly string ModelPath = "HoaxDetectionModel.zip";

    static void Main(string[] args)
    {
        var mlContext = new MLContext(seed: 0);

        if (!File.Exists(DataPath))
        {
            Console.WriteLine($"[ERROR] File data tidak ditemukan di: {Path.GetFullPath(DataPath)}");
            return;
        }

        ITransformer trainedModel = BuildAndTrainModel(mlContext, DataPath);

        // Mendapatkan skema akhir untuk penyimpanan model
        var dataLoader = mlContext.Data.CreateTextLoader<BeritaData>(separatorChar: ';', hasHeader: true);
        var dataView = dataLoader.Load(DataPath);
        var transformedDataView = trainedModel.Transform(dataView);

        // [BARU] Evaluasi Model dengan detail metrik
        EvaluateModel(mlContext, trainedModel, DataPath); 

        mlContext.Model.Save(trainedModel, transformedDataView.Schema, ModelPath); 
        Console.WriteLine($"\n[INFO] Model berhasil disimpan ke: {ModelPath}\n");

        // [BARU] Contoh Prediksi
        TestSinglePrediction(mlContext, trainedModel);

        Console.WriteLine("\nTekan tombol apapun untuk keluar...");
        Console.ReadKey();
    }
    
    // **********************************************
    // 5. Membangun dan Melatih Model (Tanpa Perubahan Logika)
    // **********************************************
    public static ITransformer BuildAndTrainModel(MLContext mlContext, string dataPath)
    {
        Console.WriteLine("[STEP 1] Memuat dan Membagi Data...");
        
        var dataLoader = mlContext.Data.CreateTextLoader<BeritaData>(separatorChar: ';', hasHeader: true);
        var fullDataView = dataLoader.Load(dataPath);

        var splitData = mlContext.Data.TrainTestSplit(fullDataView, testFraction: 0.2, seed: 0);
        var trainingDataView = splitData.TrainSet;
        
        Console.WriteLine($"[INFO] Jumlah Data Latih: {trainingDataView.GetRowCount()}");

        Console.WriteLine("\n[STEP 2] Membangun Pipeline Pelatihan...");

        var dataProcessPipeline = mlContext.Transforms.CustomMapping<LabelMappingInput, LabelMappingOutput>(
                LabelMapper.Map, 
                "LabelBooleanMapper" 
            )
            .Append(mlContext.Transforms.Text.FeaturizeText(
                outputColumnName: "Features", 
                inputColumnName: nameof(BeritaData.berita))
            )
            .AppendCacheCheckpoint(mlContext)
            .Append(mlContext.BinaryClassification.Trainers.SdcaLogisticRegression(
                labelColumnName: "Label", 
                featureColumnName: "Features")
            );

        Console.WriteLine("\n[STEP 3] Mulai Pelatihan Model...");
        
        var trainedModel = dataProcessPipeline.Fit(trainingDataView);

        Console.WriteLine("[INFO] Model Pelatihan Selesai.");
        return trainedModel;
    }


    // **********************************************
    // 6. Evaluasi Model (DENGAN METRIK MACRO & MICRO)
    // **********************************************
    public static void EvaluateModel(MLContext mlContext, ITransformer trainedModel, string dataPath)
    {
        Console.WriteLine("\n[STEP 4] Evaluasi Model...");
        
        var dataLoader = mlContext.Data.CreateTextLoader<BeritaData>(separatorChar: ';', hasHeader: true);
        var fullDataView = dataLoader.Load(dataPath);
        var splitData = mlContext.Data.TrainTestSplit(fullDataView, testFraction: 0.2, seed: 0);
        var testDataView = splitData.TestSet;

        var predictions = trainedModel.Transform(testDataView);

        var metrics = mlContext.BinaryClassification.Evaluate(predictions, "Label");

        Console.WriteLine("\n=======================================================");
        Console.WriteLine("          Metrik Evaluasi Klasifikasi Biner");
        Console.WriteLine("=======================================================");
        Console.WriteLine($"[RESULT] Akurasi Total (Micro-Akurasi): {metrics.Accuracy:P2}");
        Console.WriteLine($"[RESULT] Akurasi Rata-rata (Macro-Akurasi): {metrics.PositiveRecall * 0.5f + metrics.NegativeRecall * 0.5f:P2}");
        Console.WriteLine($"[RESULT] Area Under Curve (AUC): {metrics.AreaUnderRocCurve:P2}");
        Console.WriteLine($"[RESULT] F1-Score: {metrics.F1Score:P2}");
        Console.WriteLine("-------------------------------------------------------");
        
        // Akurasi per Label
        // PositiveRecall = Recall untuk Label 'True' (Valid)
        // NegativeRecall = Recall untuk Label 'False' (Hoax)
        Console.WriteLine($"[LABEL] Akurasi untuk Label VALID (Recall Positif): {metrics.PositiveRecall:P2}");
        Console.WriteLine($"[LABEL] Akurasi untuk Label HOAX (Recall Negatif): {metrics.NegativeRecall:P2}");
        Console.WriteLine("=======================================================\n");
    }


    // **********************************************
    // 7. Contoh Prediksi Tunggal (Tanpa Perubahan Logika)
    // **********************************************
    public static void TestSinglePrediction(MLContext mlContext, ITransformer trainedModel)
    {
        Console.WriteLine("[STEP 5] Contoh Prediksi Tunggal...");
        
        var predictionEngine = mlContext.Model.CreatePredictionEngine<BeritaData, BeritaPrediction>(trainedModel);

        var exampleHoax = new BeritaData { berita = "WA akan ditutup di seluruh Indonesia mulai pukul 18.00 sampai pukul 20.00. Semua panggilan dan pesan direkam oleh pemerintah." };
        var exampleValid = new BeritaData { berita = "Menteri BUMN Erick Thohir resmi menunjuk Basuki Tjahaja Purnama alias Ahok sebagai Komisaris Utama PT Pertamina (Persero)." };

        var predictionHoax = predictionEngine.Predict(exampleHoax);
        var predictionValid = predictionEngine.Predict(exampleValid);
        
        void DisplayPrediction(BeritaData data, BeritaPrediction prediction)
        {
            string hasil = prediction.PredictedLabel ? "VALID" : "HOAX";
            string confidence = (prediction.Probability * 100).ToString("N2");
            
            string beritaSnippet = data.berita ?? string.Empty;
            string displayBerita = beritaSnippet.Substring(0, Math.Min(beritaSnippet.Length, 60)) + "...";
            
            Console.WriteLine($"\n--- Berita: \"{displayBerita}\"");
            Console.WriteLine($"--- HASIL PREDIKSI: {hasil} (Confidence: {confidence}%)");
        }

        DisplayPrediction(exampleHoax, predictionHoax);
        DisplayPrediction(exampleValid, predictionValid);
    }
}