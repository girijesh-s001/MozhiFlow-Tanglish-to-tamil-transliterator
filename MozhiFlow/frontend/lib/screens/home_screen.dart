import 'dart:io';
import 'package:flutter/material';
import 'package:flutter/services.dart';
import 'package:image_picker/image_picker.dart';
import 'package:path_provider/path_provider.dart';
import 'package:mozhiflow/services/api_service.dart';
import 'package:mozhiflow/screens/history_screen.dart';
import 'package:mozhiflow/screens/login_screen.dart';

class HomeScreen extends StatefulWidget {
  const HomeScreen({super.key});

  @override
  State<HomeScreen> createState() => _HomeScreenState();
}

class _HomeScreenState extends State<HomeScreen> {
  final _tanglishController = TextEditingController();
  String _tamilOutput = '';
  String? _extractedTanglish;
  File? _selectedImage;
  bool _isLoading = false;
  String _currentStep = '';
  int _activeStepIndex = -1; // -1: idle, 0: prep, 1: ocr, 2: phonetic, 3: correction
  
  String? _username;
  bool _isLoggedIn = false;
  int _inputTab = 0; // 0: Text, 1: Image

  @override
  void initState() {
    super.initState();
    _checkUserStatus();
  }

  Future<void> _checkUserStatus() async {
    final token = await ApiService.getToken();
    final name = await ApiService.getUsername();
    setState(() {
      _isLoggedIn = token != null;
      _username = name;
    });
  }

  Future<void> _pickImage(ImageSource source) async {
    try {
      final picker = ImagePicker();
      final pickedFile = await picker.pickImage(source: source);
      if (pickedFile != null) {
        setState(() {
          _selectedImage = File(pickedFile.path);
          _tamilOutput = '';
          _extractedTanglish = null;
          _activeStepIndex = -1;
        });
      }
    } catch (e) {
      ScaffoldMessenger.of(context).showSnackBar(
        SnackBar(content: Text('Error picking image: $e')),
      );
    }
  }

  Future<void> _processText() async {
    final text = _tanglishController.text.trim();
    if (text.isEmpty) {
      ScaffoldMessenger.of(context).showSnackBar(
        const SnackBar(content: Text('Please enter some Tanglish text')),
      );
      return;
    }

    setState(() {
      _isLoading = true;
      _tamilOutput = '';
      _extractedTanglish = null;
    });

    // Simulate stepping through pipeline for visual micro-animations
    await _runVisualSteps(hasOCR: false);

    final result = await ApiService.transliterateText(text);

    setState(() {
      _isLoading = false;
      _activeStepIndex = -1;
    });

    if (result['success']) {
      setState(() {
        _tamilOutput = result['output'];
      });
    } else {
      ScaffoldMessenger.of(context).showSnackBar(
        SnackBar(content: Text(result['message'])),
      );
    }
  }

  Future<void> _processImage() async {
    if (_selectedImage == null) {
      ScaffoldMessenger.of(context).showSnackBar(
        const SnackBar(content: Text('Please select or capture an image first')),
      );
      return;
    }

    setState(() {
      _isLoading = true;
      _tamilOutput = '';
      _extractedTanglish = null;
    });

    // Simulate stepping through pipeline for visual micro-animations
    await _runVisualSteps(hasOCR: true);

    final result = await ApiService.transliterateImage(_selectedImage!);

    setState(() {
      _isLoading = false;
      _activeStepIndex = -1;
    });

    if (result['success']) {
      setState(() {
        _extractedTanglish = result['extracted_tanglish'];
        _tamilOutput = result['output'];
      });
    } else {
      ScaffoldMessenger.of(context).showSnackBar(
        SnackBar(content: Text(result['message'])),
      );
    }
  }

  Future<void> _runVisualSteps({required bool hasOCR}) async {
    final steps = hasOCR 
      ? ['Preprocessing image...', 'Running OCR engine...', 'Phonetic mapping...', 'Applying AI corrections...']
      : ['Phonetic mapping...', 'Applying AI corrections...'];

    int startIndex = hasOCR ? 0 : 2;

    for (int i = 0; i < steps.length; i++) {
      if (!mounted) return;
      setState(() {
        _currentStep = steps[i];
        _activeStepIndex = startIndex + i;
      });
      await Future.delayed(const Duration(milliseconds: 600));
    }
  }

  void _copyToClipboard() {
    if (_tamilOutput.isEmpty) return;
    Clipboard.setData(ClipboardData(text: _tamilOutput));
    ScaffoldMessenger.of(context).showSnackBar(
      const SnackBar(content: Text('Tamil text copied to clipboard!')),
    );
  }

  Future<void> _downloadText() async {
    if (_tamilOutput.isEmpty) return;
    try {
      final directory = await getApplicationDocumentsDirectory();
      final file = File('${directory.path}/mozhiflow_output.txt');
      await file.writeAsString(_tamilOutput);
      
      if (mounted) {
        ScaffoldMessenger.of(context).showSnackBar(
          SnackBar(content: Text('File downloaded to: ${file.path}')),
        );
      }
    } catch (e) {
      ScaffoldMessenger.of(context).showSnackBar(
        SnackBar(content: Text('Download failed: $e')),
      );
    }
  }

  void _clearAll() {
    setState(() {
      _tanglishController.clear();
      _tamilOutput = '';
      _extractedTanglish = null;
      _selectedImage = null;
      _activeStepIndex = -1;
    });
  }

  Future<void> _handleLogout() async {
    await ApiService.logout();
    await _checkUserStatus();
    if (mounted) {
      ScaffoldMessenger.of(context).showSnackBar(
        const SnackBar(content: Text('Logged out successfully')),
      );
    }
  }

  @override
  Widget build(BuildContext context) {
    return Scaffold(
      backgroundColor: const Color(0xFF0B0F19),
      appBar: AppBar(
        title: const Text(
          'MozhiFlow',
          style: TextStyle(fontWeight: FontWeight.extrabold, color: Colors.white),
        ),
        backgroundColor: const Color(0xFF161D31).withOpacity(0.8),
        elevation: 1,
        actions: [
          if (_isLoggedIn) ...[
            IconButton(
              icon: const Icon(Icons.history, color: Colors.white),
              onPressed: () {
                Navigator.push(
                  context,
                  MaterialPageRoute(builder: (context) => const HistoryScreen()),
                );
              },
            ),
            IconButton(
              icon: const Icon(Icons.logout, color: Colors.redAccent),
              onPressed: _handleLogout,
            ),
          ] else ...[
            TextButton(
              onPressed: () {
                Navigator.push(
                  context,
                  MaterialPageRoute(builder: (context) => const LoginScreen()),
                ).then((_) => _checkUserStatus());
              },
              child: const Text('Login', style: TextStyle(color: Colors.indigoAccent, fontWeight: FontWeight.bold)),
            ),
          ],
          const SizedBox(width: 8),
        ],
      ),
      body: SingleChildScrollView(
        padding: const EdgeInsets.all(20.0),
        child: Column(
          crossAxisAlignment: CrossAxisAlignment.stretch,
          children: [
            // User Header
            if (_isLoggedIn && _username != null) ...[
              Padding(
                padding: const EdgeInsets.only(bottom: 20.0),
                child: Text(
                  'Hello, $_username!',
                  style: const TextStyle(
                    color: Colors.purpleAccent, 
                    fontSize: 18, 
                    fontWeight: FontWeight.bold,
                    letterSpacing: 0.5,
                  ),
                ),
              ),
            ],

            // Input Mode Visual Selection Cards (Large, Accessible Targets)
            Row(
              children: [
                Expanded(
                  child: InkWell(
                    onTap: () => setState(() => _inputTab = 0),
                    borderRadius: BorderRadius.circular(16),
                    child: Container(
                      padding: const EdgeInsets.symmetric(vertical: 20, horizontal: 8),
                      decoration: BoxDecoration(
                        color: _inputTab == 0 ? Colors.indigo.withOpacity(0.15) : const Color(0xFF161D31),
                        border: Border.all(
                          color: _inputTab == 0 ? Colors.indigoAccent : Colors.white.withOpacity(0.05),
                          width: 2.5,
                        ),
                        borderRadius: BorderRadius.circular(16),
                        boxShadow: _inputTab == 0 ? [
                          BoxShadow(
                            color: Colors.indigoAccent.withOpacity(0.2),
                            blurRadius: 10,
                            offset: const Offset(0, 4),
                          )
                        ] : null,
                      ),
                      child: Column(
                        children: [
                          Icon(
                            Icons.keyboard_alt_outlined,
                            color: _inputTab == 0 ? Colors.indigoAccent : Colors.grey,
                            size: 36,
                          ),
                          const SizedBox(height: 8),
                          Text(
                            'Type Tanglish',
                            textAlign: TextAlign.center,
                            style: TextStyle(
                              color: _inputTab == 0 ? Colors.white : Colors.grey,
                              fontWeight: FontWeight.bold,
                              fontSize: 15,
                            ),
                          ),
                          const SizedBox(height: 4),
                          Text(
                            'Direct phonetic typing',
                            textAlign: TextAlign.center,
                            style: TextStyle(
                              color: Colors.white.withOpacity(0.35),
                              fontSize: 11,
                            ),
                          ),
                        ],
                      ),
                    ),
                  ),
                ),
                const SizedBox(width: 16),
                Expanded(
                  child: InkWell(
                    onTap: () => setState(() => _inputTab = 1),
                    borderRadius: BorderRadius.circular(16),
                    child: Container(
                      padding: const EdgeInsets.symmetric(vertical: 20, horizontal: 8),
                      decoration: BoxDecoration(
                        color: _inputTab == 1 ? Colors.indigo.withOpacity(0.15) : const Color(0xFF161D31),
                        border: Border.all(
                          color: _inputTab == 1 ? Colors.indigoAccent : Colors.white.withOpacity(0.05),
                          width: 2.5,
                        ),
                        borderRadius: BorderRadius.circular(16),
                        boxShadow: _inputTab == 1 ? [
                          BoxShadow(
                            color: Colors.indigoAccent.withOpacity(0.2),
                            blurRadius: 10,
                            offset: const Offset(0, 4),
                          )
                        ] : null,
                      ),
                      child: Column(
                        children: [
                          Icon(
                            Icons.camera_enhance_outlined,
                            color: _inputTab == 1 ? Colors.indigoAccent : Colors.grey,
                            size: 36,
                          ),
                          const SizedBox(height: 8),
                          Text(
                            'Upload Image',
                            textAlign: TextAlign.center,
                            style: TextStyle(
                              color: _inputTab == 1 ? Colors.white : Colors.grey,
                              fontWeight: FontWeight.bold,
                              fontSize: 15,
                            ),
                          ),
                          const SizedBox(height: 4),
                          Text(
                            'Scan handwritten/printed text',
                            textAlign: TextAlign.center,
                            style: TextStyle(
                              color: Colors.white.withOpacity(0.35),
                              fontSize: 11,
                            ),
                          ),
                        ],
                      ),
                    ),
                  ),
                ),
              ],
            ),
            const SizedBox(height: 24),

            // Tab 1: Text Mode
            if (_inputTab == 0) ...[
              Card(
                color: const Color(0xFF161D31),
                shape: RoundedRectangleBorder(borderRadius: BorderRadius.circular(20)),
                child: Padding(
                  padding: const EdgeInsets.all(20.0),
                  child: Column(
                    crossAxisAlignment: CrossAxisAlignment.start,
                    children: [
                      const Text(
                        'Type Tanglish input text here:',
                        style: TextStyle(color: Colors.white, fontSize: 15, fontWeight: FontWeight.bold),
                      ),
                      const SizedBox(height: 12),
                      TextField(
                        controller: _tanglishController,
                        style: const TextStyle(color: Colors.white, fontSize: 18, height: 1.4),
                        maxLines: 5,
                        decoration: InputDecoration(
                          hintText: 'e.g., epdi irukinga? nalla iruken.',
                          hintStyle: TextStyle(color: Colors.white.withOpacity(0.25)),
                          border: InputBorder.none,
                        ),
                      ),
                    ],
                  ),
                ),
              ),
              const SizedBox(height: 20),
              ElevatedButton.icon(
                onPressed: _isLoading ? null : _processText,
                icon: const Icon(Icons.translate, size: 20, color: Colors.white),
                label: const Text(
                  'Transliterate & Correct', 
                  style: TextStyle(fontSize: 17, fontWeight: FontWeight.bold, color: Colors.white),
                ),
                style: ElevatedButton.styleFrom(
                  backgroundColor: Colors.indigo,
                  padding: const EdgeInsets.symmetric(vertical: 18),
                  shape: RoundedRectangleBorder(borderRadius: BorderRadius.circular(14)),
                  elevation: 4,
                ),
              ),
            ],

            // Tab 2: Image Mode
            if (_inputTab == 1) ...[
              Card(
                color: const Color(0xFF161D31),
                shape: RoundedRectangleBorder(borderRadius: BorderRadius.circular(20)),
                child: Padding(
                  padding: const EdgeInsets.all(20.0),
                  child: Column(
                    children: [
                      if (_selectedImage != null) ...[
                        ClipRRect(
                          borderRadius: BorderRadius.circular(16),
                          child: Image.file(
                            _selectedImage!,
                            height: 240,
                            width: double.infinity,
                            fit: BoxFit.cover,
                          ),
                        ),
                        const SizedBox(height: 20),
                      ] else ...[
                        Container(
                          height: 180,
                          width: double.infinity,
                          decoration: BoxDecoration(
                            border: Border.all(color: Colors.white10, width: 2),
                            borderRadius: BorderRadius.circular(16),
                            color: Colors.black12,
                          ),
                          child: Column(
                            mainAxisAlignment: MainAxisAlignment.center,
                            children: const [
                              Icon(Icons.insert_drive_file_outlined, size: 56, color: Colors.grey),
                              SizedBox(height: 12),
                              Text(
                                'No document loaded yet', 
                                style: TextStyle(color: Colors.grey, fontSize: 15),
                              ),
                            ],
                          ),
                        ),
                        const SizedBox(height: 20),
                      ],
                      Row(
                        children: [
                          Expanded(
                            child: OutlinedButton.icon(
                              onPressed: () => _pickImage(ImageSource.gallery),
                              icon: const Icon(Icons.photo_library_outlined, size: 20),
                              label: const Text('Browse Gallery', style: TextStyle(fontSize: 14, fontWeight: FontWeight.bold)),
                              style: OutlinedButton.styleFrom(
                                foregroundColor: Colors.white,
                                side: BorderSide(color: Colors.white.withOpacity(0.12), width: 1.5),
                                padding: const EdgeInsets.symmetric(vertical: 16),
                                shape: RoundedRectangleBorder(borderRadius: BorderRadius.circular(12)),
                              ),
                            ),
                          ),
                          const SizedBox(width: 16),
                          Expanded(
                            child: OutlinedButton.icon(
                              onPressed: () => _pickImage(ImageSource.camera),
                              icon: const Icon(Icons.camera_alt_outlined, size: 20),
                              label: const Text('Capture photo', style: TextStyle(fontSize: 14, fontWeight: FontWeight.bold)),
                              style: OutlinedButton.styleFrom(
                                foregroundColor: Colors.white,
                                side: BorderSide(color: Colors.white.withOpacity(0.12), width: 1.5),
                                padding: const EdgeInsets.symmetric(vertical: 16),
                                shape: RoundedRectangleBorder(borderRadius: BorderRadius.circular(12)),
                              ),
                            ),
                          ),
                        ],
                      ),
                    ],
                  ),
                ),
              ),
              const SizedBox(height: 20),
              ElevatedButton.icon(
                onPressed: _isLoading ? null : _processImage,
                icon: const Icon(Icons.document_scanner_outlined, size: 20, color: Colors.white),
                label: const Text(
                  'Scan & Transliterate', 
                  style: TextStyle(fontSize: 17, fontWeight: FontWeight.bold, color: Colors.white),
                ),
                style: ElevatedButton.styleFrom(
                  backgroundColor: Colors.indigo,
                  padding: const EdgeInsets.symmetric(vertical: 18),
                  shape: RoundedRectangleBorder(borderRadius: BorderRadius.circular(14)),
                  elevation: 4,
                ),
              ),
            ],

            const SizedBox(height: 24),

            // Visual Processing Stepper (if loading)
            if (_isLoading) ...[
              Card(
                color: const Color(0xFF161D31),
                shape: RoundedRectangleBorder(borderRadius: BorderRadius.circular(20)),
                child: Padding(
                  padding: const EdgeInsets.all(20.0),
                  child: Column(
                    children: [
                      Row(
                        mainAxisAlignment: MainAxisAlignment.spaceAround,
                        children: List.generate(4, (index) {
                          bool isActive = _activeStepIndex == index;
                          bool isCompleted = _activeStepIndex > index;
                          Color stepColor = Colors.grey;
                          if (isActive) stepColor = Colors.indigoAccent;
                          if (isCompleted) stepColor = Colors.green;

                          return Container(
                            width: 44,
                            height: 44,
                            decoration: BoxDecoration(
                              shape: BoxShape.circle,
                              color: stepColor.withOpacity(0.15),
                              border: Border.all(color: stepColor, width: 2.5),
                            ),
                            child: Center(
                              child: isCompleted
                                  ? const Icon(Icons.check, size: 22, color: Colors.green)
                                  : Text(
                                      '${index + 1}',
                                      style: TextStyle(
                                        color: isActive ? Colors.white : Colors.grey,
                                        fontWeight: FontWeight.bold,
                                        fontSize: 15,
                                      ),
                                    ),
                            ),
                          );
                        }),
                      ),
                      const SizedBox(height: 20),
                      Text(
                        _currentStep,
                        style: const TextStyle(
                          color: Colors.white, 
                          fontStyle: FontStyle.italic,
                          fontSize: 14,
                        ),
                        textAlign: TextAlign.center,
                      ),
                      const SizedBox(height: 12),
                      const ClipRRect(
                        borderRadius: BorderRadius.all(Radius.circular(6)),
                        child: LinearProgressIndicator(
                          color: Colors.indigoAccent,
                          backgroundColor: Colors.white10,
                          minHeight: 6,
                        ),
                      ),
                    ],
                  ),
                ),
              ),
              const SizedBox(height: 20),
            ],

            // Outputs Panel (Large, Extremely Clear Typography)
            if (_extractedTanglish != null || _tamilOutput.isNotEmpty) ...[
              Card(
                color: const Color(0xFF161D31),
                shape: RoundedRectangleBorder(borderRadius: BorderRadius.circular(20)),
                child: Padding(
                  padding: const EdgeInsets.all(20.0),
                  child: Column(
                    crossAxisAlignment: CrossAxisAlignment.stretch,
                    children: [
                      if (_extractedTanglish != null) ...[
                        const Text(
                          'Extracted Tanglish text:',
                          style: TextStyle(color: Colors.grey, fontSize: 13, fontWeight: FontWeight.bold),
                        ),
                        const SizedBox(height: 6),
                        Text(
                          _extractedTanglish!,
                          style: const TextStyle(color: Colors.white70, fontSize: 15, height: 1.4),
                        ),
                        const Divider(color: Colors.white10, height: 28),
                      ],
                      const Text(
                        'Tamil Unicode Output:',
                        style: TextStyle(color: Colors.grey, fontSize: 13, fontWeight: FontWeight.bold),
                      ),
                      const SizedBox(height: 10),
                      Container(
                        padding: const EdgeInsets.all(16),
                        decoration: BoxDecoration(
                          color: Colors.emerald.withOpacity(0.08),
                          border: Border.all(color: Colors.emerald.withOpacity(0.35), width: 1.5),
                          borderRadius: BorderRadius.circular(12),
                        ),
                        child: Text(
                          _tamilOutput,
                          style: const TextStyle(
                            color: Color(0xFF34D399), // Bright readable emerald green
                            fontSize: 24, // Scaled up for Tamil complex script legibility
                            fontWeight: FontWeight.bold,
                            height: 1.6, // Spacious height
                            letterSpacing: 0.5,
                          ),
                        ),
                      ),
                      const SizedBox(height: 16),
                      Row(
                        mainAxisAlignment: MainAxisAlignment.end,
                        children: [
                          IconButton.filledTonal(
                            icon: const Icon(Icons.copy_outlined, size: 22),
                            tooltip: 'Copy to Clipboard',
                            onPressed: _copyToClipboard,
                            style: IconButton.styleFrom(
                              padding: const EdgeInsets.all(12),
                            ),
                          ),
                          const SizedBox(width: 12),
                          IconButton.filledTonal(
                            icon: const Icon(Icons.download_outlined, size: 22),
                            tooltip: 'Download Text file',
                            onPressed: _downloadText,
                            style: IconButton.styleFrom(
                              padding: const EdgeInsets.all(12),
                            ),
                          ),
                          const SizedBox(width: 12),
                          IconButton.filledTonal(
                            icon: const Icon(Icons.refresh_outlined, size: 22, color: Colors.redAccent),
                            tooltip: 'Clear fields',
                            onPressed: _clearAll,
                            style: IconButton.styleFrom(
                              padding: const EdgeInsets.all(12),
                            ),
                          ),
                        ],
                      )
                    ],
                  ),
                ),
              ),
            ],
          ],
        ),
      ),
    );
  }
}
