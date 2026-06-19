import 'dart:convert';
import 'dart:io';
import 'package:http/http.dart' as http;
import 'package:shared_preferences/shared_preferences.dart';

class ApiService {
  // Use http://10.0.2.2:8000 for Android Emulator, http://127.0.0.1:8000 for iOS/Web/Physical devices on local host.
  static const String baseUrl = 'http://127.0.0.1:8000';

  static Future<String?> getToken() async {
    final prefs = await SharedPreferences.getInstance();
    return prefs.getString('token');
  }

  static Future<void> saveToken(String token, String username) async {
    final prefs = await SharedPreferences.getInstance();
    await prefs.setString('token', token);
    await prefs.setString('username', username);
  }

  static Future<void> logout() async {
    final prefs = await SharedPreferences.getInstance();
    await prefs.remove('token');
    await prefs.remove('username');
  }

  static Future<String?> getUsername() async {
    final prefs = await SharedPreferences.getInstance();
    return prefs.getString('username');
  }

  static Future<Map<String, String>> _getHeaders() async {
    final token = await getToken();
    final headers = <String, String>{};
    if (token != null) {
      headers['Authorization'] = 'Bearer $token';
    }
    return headers;
  }

  // Auth: Register
  static Future<Map<String, dynamic>> register(String username, String password) async {
    final url = Uri.parse('$baseUrl/auth/register');
    final response = await http.post(
      url,
      body: {
        'username': username,
        'password': password,
      },
    );

    final data = jsonDecode(response.body);
    if (response.statusCode == 201) {
      return {'success': true, 'message': data['message']};
    } else {
      return {'success': false, 'message': data['detail'] ?? 'Registration failed'};
    }
  }

  // Auth: Login
  static Future<Map<String, dynamic>> login(String username, String password) async {
    final url = Uri.parse('$baseUrl/auth/login');
    final response = await http.post(
      url,
      body: {
        'username': username,
        'password': password,
      },
    );

    final data = jsonDecode(response.body);
    if (response.statusCode == 200) {
      await saveToken(data['access_token'], data['username']);
      return {'success': true, 'username': data['username']};
    } else {
      return {'success': false, 'message': data['detail'] ?? 'Login failed'};
    }
  }

  // Transliterate Text
  static Future<Map<String, dynamic>> transliterateText(String text) async {
    final url = Uri.parse('$baseUrl/transliterate/text');
    final headers = await _getHeaders();
    
    final response = await http.post(
      url,
      headers: headers,
      body: {'text': text},
    );

    final data = jsonDecode(response.body);
    if (response.statusCode == 200) {
      return {'success': true, 'output': data['output']};
    } else {
      return {'success': false, 'message': data['detail'] ?? 'Transliteration failed'};
    }
  }

  // Transliterate Image
  static Future<Map<String, dynamic>> transliterateImage(File imageFile) async {
    final url = Uri.parse('$baseUrl/transliterate/image');
    final headers = await _getHeaders();
    
    final request = http.MultipartRequest('POST', url)
      ..headers.addAll(headers)
      ..files.add(await http.MultipartFile.fromPath('file', imageFile.path));

    final streamedResponse = await request.send();
    final response = await http.Response.fromStream(streamedResponse);
    final data = jsonDecode(response.body);

    if (response.statusCode == 200) {
      return {
        'success': true,
        'extracted_tanglish': data['extracted_tanglish'],
        'output': data['output'],
      };
    } else {
      return {'success': false, 'message': data['detail'] ?? 'Image processing failed'};
    }
  }

  // Get History
  static Future<List<dynamic>> getHistory() async {
    final url = Uri.parse('$baseUrl/history');
    final headers = await _getHeaders();
    
    final response = await http.get(url, headers: headers);
    if (response.statusCode == 200) {
      return jsonDecode(response.body);
    } else {
      throw Exception(jsonDecode(response.body)['detail'] ?? 'Failed to load history');
    }
  }

  // Delete History Item
  static Future<bool> deleteHistoryItem(int id) async {
    final url = Uri.parse('$baseUrl/history/$id');
    final headers = await _getHeaders();
    
    final response = await http.delete(url, headers: headers);
    return response.statusCode == 200;
  }

  // Clear History
  static Future<bool> clearHistory() async {
    final url = Uri.parse('$baseUrl/history');
    final headers = await _getHeaders();
    
    final response = await http.delete(url, headers: headers);
    return response.statusCode == 200;
  }
}
