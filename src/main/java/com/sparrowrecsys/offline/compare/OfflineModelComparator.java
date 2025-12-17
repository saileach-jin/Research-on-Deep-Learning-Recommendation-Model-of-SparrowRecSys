package com.sparrowrecsys.offline.compare;

import com.sparrowrecsys.online.config.ModelConfig;
import com.sparrowrecsys.online.model.Embedding;
import com.sparrowrecsys.online.util.Utility;

import java.io.File;
import java.io.BufferedWriter;
import java.io.FileWriter;
import java.net.URL;
import java.util.*;

public class OfflineModelComparator {
    static class RatingRec {
        int userId;
        int movieId;
        float score;
        long timestamp;
    }

    static Map<Integer, List<RatingRec>> loadRatings(String ratingsPath) throws Exception {
        Map<Integer, List<RatingRec>> map = new HashMap<>();
        boolean skip = true;
        try (Scanner scanner = new Scanner(new File(ratingsPath))) {
            while (scanner.hasNextLine()) {
                String line = scanner.nextLine();
                if (skip) {
                    skip = false;
                    continue;
                }
                String[] parts = line.split(",");
                if (parts.length != 4) continue;
                RatingRec r = new RatingRec();
                r.userId = Integer.parseInt(parts[0]);
                r.movieId = Integer.parseInt(parts[1]);
                r.score = Float.parseFloat(parts[2]);
                r.timestamp = Long.parseLong(parts[3]);
                map.computeIfAbsent(r.userId, k -> new ArrayList<>()).add(r);
            }
        }
        for (List<RatingRec> list : map.values()) {
            list.sort(Comparator.comparingLong(a -> a.timestamp));
        }
        return map;
    }

    static Map<Integer, Embedding> loadMovieEmbeddings(String movieEmbPath) throws Exception {
        Map<Integer, Embedding> embMap = new HashMap<>();
        try (Scanner scanner = new Scanner(new File(movieEmbPath))) {
            while (scanner.hasNextLine()) {
                String line = scanner.nextLine();
                if (line == null) continue;
                line = line.trim();
                if (line.isEmpty()) continue;
                if (line.toLowerCase().contains("vector") || line.toLowerCase().contains("movieid")) {
                    continue;
                }
                String idStr;
                String embStr;
                if (line.contains(":")) {
                    String[] parts = line.split(":", 2);
                    if (parts.length != 2) continue;
                    idStr = parts[0].trim();
                    embStr = parts[1].trim();
                } else if (line.contains(",")) {
                    String[] parts = line.split(",", 2);
                    if (parts.length != 2) continue;
                    idStr = parts[0].trim();
                    embStr = parts[1].trim();
                } else {
                    continue;
                }
                try {
                    int id = Integer.parseInt(idStr);
                    embMap.put(id, Utility.parseEmbStr(embStr));
                } catch (NumberFormatException ignored) {}
            }
        }
        return embMap;
    }

    static Embedding buildUserEmbedding(List<RatingRec> train, Map<Integer, Embedding> movieEmbMap) {
        int dim = -1;
        double[] sum = null;
        int count = 0;
        for (RatingRec r : train) {
            if (r.score < 3.5f) continue;
            Embedding e = movieEmbMap.get(r.movieId);
            if (e == null || e.getEmbVector() == null) continue;
            ArrayList<Float> v = e.getEmbVector();
            if (dim < 0) {
                dim = v.size();
                sum = new double[dim];
            }
            if (v.size() != dim) continue;
            for (int i = 0; i < dim; i++) sum[i] += v.get(i);
            count++;
        }
        if (count == 0 || dim <= 0) return null;
        ArrayList<Float> avg = new ArrayList<>();
        for (int i = 0; i < dim; i++) avg.add((float)(sum[i] / count));
        return new Embedding(avg);
    }

    static List<Integer> rankTopK(Embedding userEmb, Map<Integer, Embedding> movieEmbMap, Set<Integer> exclude, int k) {
        PriorityQueue<Map.Entry<Integer, Double>> heap = new PriorityQueue<>(Comparator.comparingDouble(Map.Entry::getValue));
        for (Map.Entry<Integer, Embedding> e : movieEmbMap.entrySet()) {
            int mid = e.getKey();
            if (exclude.contains(mid)) continue;
            double s = userEmb.calculateSimilarity(e.getValue());
            Map.Entry<Integer, Double> entry = new AbstractMap.SimpleEntry<>(mid, s);
            if (heap.size() < k) {
                heap.offer(entry);
            } else if (heap.peek().getValue() < s) {
                heap.poll();
                heap.offer(entry);
            }
        }
        List<Map.Entry<Integer, Double>> sorted = new ArrayList<>(heap);
        sorted.sort(Map.Entry.comparingByValue(Comparator.reverseOrder()));
        List<Integer> res = new ArrayList<>();
        for (Map.Entry<Integer, Double> entry : sorted) res.add(entry.getKey());
        return res;
    }

    static double ndcgAtK(List<Integer> topK, Set<Integer> rel, int k) {
        double dcg = 0.0;
        for (int i = 0; i < topK.size() && i < k; i++) {
            if (rel.contains(topK.get(i))) dcg += 1.0 / (Math.log(i + 2) / Math.log(2));
        }
        double idcg = 0.0;
        int relCount = Math.min(rel.size(), k);
        for (int i = 0; i < relCount; i++) idcg += 1.0 / (Math.log(i + 2) / Math.log(2));
        if (idcg == 0.0) return 0.0;
        return dcg / idcg;
    }

    static double mapAtK(List<Integer> topK, Set<Integer> rel, int k) {
        if (topK.isEmpty() || rel.isEmpty()) return 0.0;
        double sum = 0.0;
        int hits = 0;
        for (int i = 0; i < topK.size() && i < k; i++) {
            if (rel.contains(topK.get(i))) {
                hits++;
                sum += (double) hits / (i + 1);
            }
        }
        int denom = Math.min(rel.size(), k);
        if (denom == 0) return 0.0;
        return sum / denom;
    }

    static double mrrAtK(List<Integer> topK, Set<Integer> rel, int k) {
        for (int i = 0; i < topK.size() && i < k; i++) {
            if (rel.contains(topK.get(i))) {
                return 1.0 / (i + 1);
            }
        }
        return 0.0;
    }

    static class Metrics {
        double precision;
        double recall;
        double ndcg;
        int userEvaluated;
        int movieEmbCoverage;
    }

    static Metrics evaluateVersion(String ratingsPath, String movieEmbPath, int k) throws Exception {
        Map<Integer, List<RatingRec>> ratings = loadRatings(ratingsPath);
        Map<Integer, Embedding> movieEmbMap = loadMovieEmbeddings(movieEmbPath);
        int embCoverage = movieEmbMap.size();
        int users = 0;
        double sumP = 0.0, sumR = 0.0, sumN = 0.0;
        for (Map.Entry<Integer, List<RatingRec>> e : ratings.entrySet()) {
            List<RatingRec> list = e.getValue();
            List<RatingRec> positives = new ArrayList<>();
            for (RatingRec r : list) if (r.score >= 3.5f) positives.add(r);
            if (positives.size() < 2) continue;
            int split = positives.size() - 1;
            List<RatingRec> train = positives.subList(0, split);
            List<RatingRec> test = positives.subList(split, positives.size());
            Embedding ue = buildUserEmbedding(train, movieEmbMap);
            if (ue == null) continue;
            Set<Integer> exclude = new HashSet<>();
            for (RatingRec r : train) exclude.add(r.movieId);
            List<Integer> topK = rankTopK(ue, movieEmbMap, exclude, k);
            Set<Integer> rel = new HashSet<>();
            for (RatingRec r : test) rel.add(r.movieId);
            int hit = 0;
            for (Integer mid : topK) if (rel.contains(mid)) hit++;
            double p = topK.isEmpty() ? 0.0 : (double) hit / topK.size();
            double r = rel.isEmpty() ? 0.0 : (double) hit / rel.size();
            double n = ndcgAtK(topK, rel, k);
            sumP += p; sumR += r; sumN += n;
            users++;
        }
        Metrics m = new Metrics();
        m.precision = users == 0 ? 0.0 : sumP / users;
        m.recall = users == 0 ? 0.0 : sumR / users;
        m.ndcg = users == 0 ? 0.0 : sumN / users;
        m.userEvaluated = users;
        m.movieEmbCoverage = embCoverage;
        return m;
    }

    static class MetricsEx {
        double precision;
        double recall;
        double ndcg;
        double map;
        double mrr;
        int userEvaluated;
        int movieEmbCoverage;
    }

    static MetricsEx evaluateVersionKs(String ratingsPath, String movieEmbPath, int k) throws Exception {
        Map<Integer, List<RatingRec>> ratings = loadRatings(ratingsPath);
        Map<Integer, Embedding> movieEmbMap = loadMovieEmbeddings(movieEmbPath);
        int embCoverage = movieEmbMap.size();
        int userLimit = Integer.getInteger("omc.userLimit", 0) != null ? Integer.getInteger("omc.userLimit", 0) : 0;
        int movieLimit = Integer.getInteger("omc.movieLimit", 0) != null ? Integer.getInteger("omc.movieLimit", 0) : 0;
        if (movieLimit > 0 && embCoverage > movieLimit) {
            Map<Integer, Embedding> trimmed = new HashMap<>();
            int c = 0;
            for (Map.Entry<Integer, Embedding> e : movieEmbMap.entrySet()) {
                trimmed.put(e.getKey(), e.getValue());
                if (++c >= movieLimit) break;
            }
            movieEmbMap = trimmed;
            embCoverage = movieEmbMap.size();
        }
        int users = 0;
        double sumP = 0.0, sumR = 0.0, sumN = 0.0, sumMAP = 0.0, sumMRR = 0.0;
        long lastLog = System.currentTimeMillis();
        for (Map.Entry<Integer, List<RatingRec>> e : ratings.entrySet()) {
            List<RatingRec> list = e.getValue();
            List<RatingRec> positives = new ArrayList<>();
            for (RatingRec r : list) if (r.score >= 3.5f) positives.add(r);
            if (positives.size() < 2) continue;
            int split = positives.size() - 1;
            List<RatingRec> train = positives.subList(0, split);
            List<RatingRec> test = positives.subList(split, positives.size());
            Embedding ue = buildUserEmbedding(train, movieEmbMap);
            if (ue == null) continue;
            Set<Integer> exclude = new HashSet<>();
            for (RatingRec r : train) exclude.add(r.movieId);
            List<Integer> topK = rankTopK(ue, movieEmbMap, exclude, k);
            Set<Integer> rel = new HashSet<>();
            for (RatingRec r : test) rel.add(r.movieId);
            int hit = 0;
            for (Integer mid : topK) if (rel.contains(mid)) hit++;
            double p = topK.isEmpty() ? 0.0 : (double) hit / topK.size();
            double r = rel.isEmpty() ? 0.0 : (double) hit / rel.size();
            double n = ndcgAtK(topK, rel, k);
            double ap = mapAtK(topK, rel, k);
            double rr = mrrAtK(topK, rel, k);
            sumP += p; sumR += r; sumN += n; sumMAP += ap; sumMRR += rr;
            users++;
            if (users % 1000 == 0 || System.currentTimeMillis() - lastLog > 5000) {
                System.out.println("progress users=" + users);
                lastLog = System.currentTimeMillis();
            }
            if (userLimit > 0 && users >= userLimit) break;
        }
        MetricsEx m = new MetricsEx();
        if (users == 0) {
            m.precision = 0.0; m.recall = 0.0; m.ndcg = 0.0; m.map = 0.0; m.mrr = 0.0;
        } else {
            m.precision = sumP / users;
            m.recall = sumR / users;
            m.ndcg = sumN / users;
            m.map = sumMAP / users;
            m.mrr = sumMRR / users;
        }
        m.userEvaluated = users;
        m.movieEmbCoverage = embCoverage;
        return m;
    }

    public static void main(String[] args) throws Exception {
        URL webRootLocation = OfflineModelComparator.class.getResource("/webroot/");
        if (webRootLocation == null) {
            throw new IllegalStateException("webroot not found");
        }
        File rootDir = new File(webRootLocation.toURI());
        File sampleDataDir = new File(rootDir, "sampledata");
        File modelDataDirDefault = new File(rootDir, "modeldata");
        String ratingsPath = (args != null && args.length > 1 && args[1] != null && !args[1].isEmpty())
                ? args[1]
                : new File(sampleDataDir, "ratings.csv").getPath();
        File modelDataDir = (args != null && args.length > 2 && args[2] != null && !args[2].isEmpty())
                ? new File(args[2])
                : modelDataDirDefault;
        int[] ks;
        if (args != null && args.length > 0) {
            String[] parts = args[0].split(",");
            ks = new int[parts.length];
            for (int i = 0; i < parts.length; i++) ks[i] = Integer.parseInt(parts[i].trim());
        } else {
            ks = new int[]{5, 10, 20};
        }
        for (int k : ks) {
            System.out.println("Offline comparison@K=" + k);
        }
        String outPath = (args != null && args.length > 3 && args[3] != null && !args[3].isEmpty())
                ? args[3]
                : new File("offline_metrics.txt").getPath();
        StringBuilder sb = new StringBuilder();
        sb.append("Offline Model Comparison\n");
        sb.append("ratings=").append(ratingsPath).append("\n");
        sb.append("modeldata=").append(modelDataDir.getPath()).append("\n\n");
        for (int k : ks) {
            for (ModelConfig.ModelVersion v : ModelConfig.getAllModelVersions()) {
                File embFile = new File(modelDataDir, v.getItemEmbFile());
                if (!embFile.exists()) {
                    File fallbackEmb = new File(new File("src/main/resources/webroot/modeldata"), v.getItemEmbFile());
                    if (fallbackEmb.exists()) {
                        embFile = fallbackEmb;
                    } else {
                        String line = String.format(Locale.US,
                                "K=%d Version=%s | SKIPPED (embedding file not found: %s)", k, v.name(), embFile.getPath());
                        System.out.println(line);
                        sb.append(line).append("\n");
                        continue;
                    }
                }
                try {
                    long t0 = System.currentTimeMillis();
                    MetricsEx m = evaluateVersionKs(ratingsPath, embFile.getPath(), k);
                    long t1 = System.currentTimeMillis();
                    String line = String.format(Locale.US,
                            "K=%d Version=%s | P@%d=%.4f R@%d=%.4f NDCG@%d=%.4f MAP@%d=%.4f MRR@%d=%.4f | users=%d | movieEmb=%d | time=%.2fs",
                            k, v.name(), k, m.precision, k, m.recall, k, m.ndcg, k, m.map, k, m.mrr, m.userEvaluated, m.movieEmbCoverage, (t1 - t0) / 1000.0);
                    System.out.println(line);
                    sb.append(line).append("\n");
                } catch (Exception ex) {
                    String line = String.format(Locale.US,
                            "K=%d Version=%s | ERROR (%s)", k, v.name(), ex.getMessage());
                    System.out.println(line);
                    sb.append(line).append("\n");
                }
            }
            sb.append("\n");
        }
        try (BufferedWriter bw = new BufferedWriter(new FileWriter(outPath))) {
            bw.write(sb.toString());
        } catch (Exception e) {
            System.out.println("Write metrics failed: " + e.getMessage());
        }
    }
}
